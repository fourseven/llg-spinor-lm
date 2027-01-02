"""Unit tests for Qwen3-0.6B Euclidean looped graft control."""

import torch

from experiments.r12b_qwen_euclidean_graft_control.graft import EuclideanPostRMSNormLoopGraft
from tiny_tool_router.train_student_arms import DAlembertSpinorLoopGraft


def test_parameter_parity_and_zero_shock():
    s2 = DAlembertSpinorLoopGraft(d_model=1024, n_heads=48, n_ticks=6, hidden_mlp=256)
    euc = EuclideanPostRMSNormLoopGraft(d_model=1024, n_heads=48, n_ticks=6, hidden_mlp=256)
    p_s2 = sum(p.numel() for p in s2.parameters())
    p_euc = sum(p.numel() for p in euc.parameters())
    assert abs(p_euc - p_s2) / p_s2 < 0.002, f"Param mismatch: s2={p_s2} vs euc={p_euc}"

    x = torch.randn(2, 8, 1024)
    # Zero-shock identity at init
    assert torch.allclose(s2(x), x, atol=1e-7)
    assert torch.allclose(euc(x), x, atol=1e-7)
    assert euc.last_eq_vel is not None and euc.last_eq_vel.shape == (2, 8)


def test_adaptive_halting_and_gradients():
    euc = EuclideanPostRMSNormLoopGraft(d_model=128, n_heads=12, n_ticks=6, hidden_mlp=64)
    # Non-zero out_proj to verify backward into inner loop
    torch.nn.init.normal_(euc.out_proj.weight, std=0.02)
    x = torch.randn(2, 5, 128, requires_grad=True)
    y = euc(x)
    loss = y.pow(2).mean() + 0.05 * euc.last_eq_vel.pow(2).mean()
    loss.backward()
    assert x.grad is not None and x.grad.abs().sum() > 0
    assert euc.rx_in.weight.grad is not None and euc.rx_in.weight.grad.abs().sum() > 0

    euc.eval()
    euc.halt_eps = 10.0  # should halt at step 1
    euc.last_halt_steps = []
    with torch.no_grad():
        _ = euc(x.detach())
    assert euc.last_halt_steps and all(s == 1.0 for s in euc.last_halt_steps[0])
