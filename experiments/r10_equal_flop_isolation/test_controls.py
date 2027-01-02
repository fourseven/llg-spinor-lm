"""Check the actual A/B contrasts before interpreting perplexities."""

import math
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from experiments.r10_equal_flop_isolation import run
from experiments.r10_equal_flop_isolation.run import BS, D, H, T, r8, r9


@pytest.mark.parametrize("mode", ["post_decay", "spin_static", "decay_time"])
def test_controls(mode):
    torch.manual_seed(42)
    m = run.build(mode, 37)
    torch.manual_seed(42)
    ref = r9.build("decay" if mode == "decay_time" else "no_cap", 37)
    assert sum(p.numel() for p in m.parameters()) + (50257 - 37) * D == 28959050
    torch.testing.assert_close(m.state_dict(), ref.state_dict(), atol=0, rtol=0)
    ids = torch.randint(5, (2, 11))
    y, loss = m(ids, ids.roll(-1, 1))
    loss.backward()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters()
    )
    torch.testing.assert_close(y[:1, :7], m(ids[:1, :7])[0], atol=1e-5, rtol=1e-5)
    if mode != "decay_time":
        assert len(m.blocks) == 3
        for block in m.blocks:
            assert block.mlp.w3.in_features == 1920
            assert torch.all(block.raw.grad.abs().sum(1) > 0)
    if mode == "spin_static":
        # Independently disable only the key multiplier on R9's uncapped path.
        def static(q, k, v, cos, sin, raw, selective, haar):
            assert selective and haar
            return original(q, k, v, cos, sin, raw, False, True)

        original = r9.loxo_rel
        with patch.object(r9, "loxo_rel", static):
            torch.testing.assert_close(y, ref(ids)[0], atol=0, rtol=0)


def test_post_attention():
    block = run.PostDecay()
    with torch.no_grad():
        block.raw[1].add_(0.6)
        block.gain[1].uniform_(0.8, 1.2)
    t = 8
    x = torch.randn(2, t, D)
    cos, sin = r8.precompute_rope_2d(t, D // H // 2)
    q, k, v = [a.view(2, t, H, -1).transpose(1, 2) for a in block.qkv(x).chunk(3, -1)]
    q, k = [r8.apply_standard_rope(a, cos, sin) for a in (q, k)]
    lag = torch.arange(t)[:, None] - torch.arange(t)
    logits = (q @ k.mT) / math.sqrt(D // H) - F.softplus(block.raw[1])[
        :, None, None
    ] * lag
    a = logits.masked_fill(lag < 0, -torch.inf).softmax(-1) @ v
    h = F.rms_norm(
        x + block.proj(a.transpose(1, 2).reshape_as(x)),
        (D,),
        block.gain[1, 0],
        eps=1e-6,
    )
    expected = F.rms_norm(h + block.mlp(h), (D,), block.gain[1, 1], eps=1e-6)
    torch.testing.assert_close(block(x, None, cos, sin, 1), expected)


def test_training_only_compilation():
    ids = torch.randint(5, (1, 7))
    with patch.object(torch, "compile", return_value=run.mobius_step) as compile_step:
        torch.manual_seed(42)
        m = run.build("spin_compiled", 37)
        compile_step.assert_called_once_with(run.mobius_step, fullgraph=True)
    torch.manual_seed(42)
    ref = r9.build("no_cap", 37)(ids)[0]
    with patch.object(run, "mobius_step", wraps=run.mobius_step) as eager:
        torch.testing.assert_close(m(ids)[0], ref)
        assert eager.call_count == 0
        torch.testing.assert_close(m.eval()(ids)[0], ref)
        assert eager.call_count == 12


def test_longer_stream():
    train = range(15000116)
    starts = torch.randint(
        0,
        len(train) - T - 1,
        (1500, BS),
        generator=torch.Generator().manual_seed(12345),
    )
    extended = run.extend((train, None, starts, None, None, 50257))[2]
    assert extended.shape == (run.LONG_STEPS, BS)
    assert torch.equal(extended[:1500], starts)
    assert not torch.equal(extended[1500:], starts[: run.LONG_STEPS - 1500])


def test_linear_budget_by_forward_hooks():
    from experiments.r10_equal_flop_isolation.collect import dense_cost

    # Verify repeated use of shared weights and the tied output are counted.
    for mode in ("post_decay", "spin_static", "decay_time"):
        m = run.build(mode, 37)
        calls = []

        def record(module, args, output, calls=calls):
            calls.append(module.weight.numel())

        for module in m.modules():
            if isinstance(module, torch.nn.Linear):
                module.register_forward_hook(record)
        with torch.no_grad():
            m(torch.randint(5, (1, 7)))
        cost = dense_cost({"mode": mode, "tokens": 7}, 37)
        assert sum(calls) * 6 == cost["all_linear_flops_per_token"]
        assert 7 * sum(calls) * 6 == cost["train_linear_flops"]


def test_frontier_ties_and_dominance():
    from experiments.r10_equal_flop_isolation.figures import frontier

    points = [(2, 5, "b"), (1, 9, "a"), (2, 4, "c"), (3, 5, "d"), (4, 3, "e")]
    assert list(frontier(points)) == [points[1], points[2], points[4]]
