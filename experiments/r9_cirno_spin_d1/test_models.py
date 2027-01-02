"""Small CPU checks, including compatibility with the unmodified R8 module."""

import pytest
import torch

pytest.importorskip("datasets")
pytest.importorskip("tiktoken")
from experiments.r9_cirno_spin_d1 import language
from experiments.r9_cirno_spin_d1.depth import DepthLM, geometry


@pytest.mark.parametrize("mode", language.MODES)
def test_loop_and_baseline(mode):
    torch.manual_seed(42)
    m = language.build(mode, 37)
    n = sum(p.numel() for p in m.blocks.parameters())
    assert n == 5975424 + (0 if mode in ("post", "rope") else 36)
    # Repeated candidate tokens exercise the 3-tier copy path.
    tokens = torch.randint(5, (2, 13))
    y, loss = m(tokens, tokens.roll(-1, 1))
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
    torch.testing.assert_close(y[:1, :7], m(tokens[:1, :7])[0], atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("mode", ["post", "llg", "spin", "cap"])
def test_shared_depth(mode):
    net = DepthLM(65, True, mode)
    x = torch.randint(65, (2, 12))
    assert len(net.layers) == 1
    g = geometry(net, x, x.roll(-1, 1))
    assert all(len(v) == 17 and torch.isfinite(torch.tensor(v)).all() for v in g.values())
