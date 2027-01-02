import pytest
import torch
import torch.nn.functional as F

from experiments.r9_cirno_spin_d1.numerics import identities
from llg_spinor.spin_d1 import boost, loxo_rel, mobius_step, passive_rates, zeeman_cap


def test_precision_and_llg():
    identities()


@pytest.mark.parametrize("d", [3, 7, 64])
def test_inverse_and_derivatives(d):
    x = F.normalize(torch.randn(3, d, dtype=torch.double), dim=-1)
    b = torch.randn_like(x) * 0.02
    torch.testing.assert_close(boost(boost(x, b), -b), x)
    assert torch.autograd.gradcheck(mobius_step, (x.requires_grad_(), b.requires_grad_()))


def test_no_sqrt_in_update():
    from torch.fx.experimental.proxy_tensor import make_fx

    for d in (3, 64):
        g = make_fx(mobius_step, tracing_mode="real")(
            torch.rand(2, d), torch.rand(2, d), 0.35, 1.0, 1.0
        )
        assert all(
            "sqrt" not in str(n.target) and "norm" not in str(n.target) for n in g.graph.nodes
        )


def test_cap():
    a = F.normalize(torch.randn(32, 64), dim=-1)
    torch.testing.assert_close(zeeman_cap(-a, a), a)
    x = a
    for _ in range(100):
        x = zeeman_cap(mobius_step(x, torch.randn_like(x)), a)
        assert (x * a).sum(-1).min() >= 0.6 - 1e-5
        torch.testing.assert_close(x.norm(dim=-1), torch.ones(32))


@pytest.mark.parametrize("selective", [True, False])
def test_passivity_and_relative_attention(selective):
    q, k, v = torch.randn(3, 2, 3, 5, 4)
    phi = torch.arange(5)[:, None] * torch.tensor([1.0, 0.01])
    raw = torch.tensor([-8.0, -2.0, 1.0], requires_grad=True)
    rates = passive_rates(raw, torch.tensor([-100.0, 0.0, 100.0]))
    assert (rates > 0).all() and (torch.exp(-rates) <= 1).all()

    def apply(q, k, v, p):
        return loxo_rel(q, k, v, p.cos(), p.sin(), raw, selective)

    y = apply(q, k, v, phi)
    torch.testing.assert_close(y, apply(q, k, v, phi + 0.9))
    torch.testing.assert_close(y[:, :, :3], apply(q[:, :, :3], k[:, :, :3], v[:, :, :3], phi))
    assert torch.isfinite(torch.autograd.grad(y.sum(), raw)[0]).all()
    if not selective:

        def unit(z):
            t = z.transpose(1, 2)
            return F.normalize(t.flatten(2), dim=-1).view_as(t).transpose(1, 2)

        # Independent complex representation of R_i q and R_j k.
        def rot(z):
            return torch.view_as_complex(unit(z).contiguous().view(2, 3, 5, 2, 2)) * torch.exp(
                1j * phi
            )

        lag = torch.arange(5)[:, None] - torch.arange(5)
        logits = (rot(q) @ rot(k).mH).real * 6 - F.softplus(raw)[:, None, None] * lag
        torch.testing.assert_close(y, logits.masked_fill(lag < 0, -torch.inf).softmax(-1) @ v)
