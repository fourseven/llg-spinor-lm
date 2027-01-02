import pytest
import torch
import torch.nn.functional as F

from experiments.r11_ttt_vs_3tier.models import MODES, Model, ThreeTier, step
from experiments.r11_ttt_vs_3tier.synthetic import N, evaluation, fingerprints, generate

torch.set_num_threads(2)


@pytest.mark.parametrize("small,total", [(False, 28980516), (True, 1795800)])
def test_parity(small, total):
    for mode in MODES:
        model = Model(mode, small)
        assert sum(p.numel() for p in model.parameters() if p.requires_grad) == total
        assert model.lm_head.weight is model.tok_emb.weight


@pytest.mark.parametrize("small", [False, True])
@pytest.mark.parametrize("mode", MODES)
@torch.no_grad()
def test_no_future(mode, small):
    torch.manual_seed(311)
    model = Model(mode, small).eval()
    x = torch.randint(0, 7, (1, 35))
    y = model(x)
    # Single-token perturbations including repeated copy candidates and a partial chunk.
    for start in range(1, 35, 4):
        ids = torch.arange(start, min(start + 4, 35))
        changed = x.repeat(len(ids), 1)
        changed[torch.arange(len(ids)), ids] += 11
        after = model(changed)
        for j, t in enumerate(ids):
            assert (after[j, :t] - y[0, :t]).abs().max() < 1e-5
    for t in (1, 9, 15, 16, 17, 24, 31, 32, 33):
        changed = x.clone()
        changed[:, t:] = 2
        assert (model(changed)[:, :t] - y[:, :t]).abs().max() < 1e-5


@pytest.mark.parametrize("mlp", [False, True])
@pytest.mark.parametrize("d,hidden", [(32, 64), (48, 72)])
def test_gradient(mlp, d, hidden):
    torch.manual_seed(47)
    k, v = torch.randn(2, 2, 3, 16, d)
    eta = 0.04 * torch.rand(2, 3, 16, 1)
    keep = 1 - 0.005 * torch.rand_like(eta)
    dims = [(d, hidden), (hidden, d)] if mlp else [(d, d)]
    ws = [(torch.randn(2, 3, i, j) / i**0.5).requires_grad_() for i, j in dims]
    pred = k + F.gelu(k @ ws[0]) @ ws[1] if mlp else k @ ws[0]
    err = (F.layer_norm(pred, (d,)) - v).square().sum(-1, keepdim=True)
    grads = torch.autograd.grad((eta * err).sum() / 16, ws)
    for w, g, out in zip(ws, grads, step(ws, k, v, eta, keep)):
        expected = keep.prod(-2, keepdim=True) * w - g
        assert (expected - out).abs().max() < 1e-5


@pytest.mark.parametrize("mode", MODES)
def test_backward(mode):
    model = Model(mode, True)
    ids = torch.randint(0, 6, (3, 48))
    model(ids)[:, -1].square().mean().backward()
    for name, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name


def test_copy_equivalence():
    mem = ThreeTier(192, 128)
    idx = torch.randint(0, 5, (2, 16))
    h = torch.randn(2, 16, 192)
    head = torch.nn.Linear(192, 128)
    dense = mem.enrich_and_add_copy(idx, h, head, torch.nn.Identity())
    mem.vocab_size = 257
    sparse = mem.enrich_and_add_copy(idx, h, head, torch.nn.Identity())
    torch.testing.assert_close(dense, sparse, atol=1e-6, rtol=0)


def test_data():
    test = evaluation()
    seen = set()
    for t, (x, y) in test.items():
        a, b = generate("test", t, 0, N * 2)
        assert torch.equal(a, x) and torch.equal(b, y)
        assert len(fingerprints(x)) == 2 * N
        seen.update(fingerprints(x))
        for i, seq in enumerate(x):
            writes = seq[:-4].reshape(-1, 4)
            positions = torch.where(writes[:, 2] == seq[-1])[0]
            vals = writes[positions, 3]
            assert len(vals) == len(vals.unique()) == (4 if i % 2 else 1)
            assert vals[-1] == y[i]
            assert positions[-1] * 4 + 3 < t - 16
            if not i % 2:
                assert positions[-1] < t // 16
    for i in range(500):
        x, y = generate("train", 256, i)
        assert seen.isdisjoint(fingerprints(x))
        seen.update(fingerprints(x))
        a, b = generate("train", 256, i)
        assert torch.equal(a, x) and torch.equal(b, y)


@pytest.mark.parametrize("mlp", [False, True])
def test_previous_chunk_only_and_state_reset(mlp):
    from experiments.r11_ttt_vs_3tier.models import FastWeights

    torch.manual_seed(11)
    layer = FastWeights(192, mlp)
    x = torch.randn(2, 33, 192)
    with torch.no_grad():
        reference = layer(x)
        changed = x.clone()
        changed[0, 0] += torch.randn(192)
        changed_y = layer(changed)
        assert torch.equal(changed_y[0, 1:16], reference[0, 1:16])
        assert (changed_y[0, 16:] - reference[0, 16:]).abs().max() > 1e-5
        assert torch.equal(changed_y[1], reference[1])
        assert torch.equal(reference, layer(x))
