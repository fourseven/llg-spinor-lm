"""Unit tests for R13 zero-shock One-Way Active depth+width expansion."""

import torch
import torch.nn.functional as F

from experiments.r13_progressive_growth.growth import GrowableLlamaDecay


def test_exact_param_parity_and_zero_shock():
    torch.manual_seed(42)
    full = GrowableLlamaDecay(n_layers=6, ff=888, d=384, n_heads=6, vocab=50257)
    full_params = sum(p.numel() for p in full.parameters())
    assert full_params == 28980516, f"Expected R11 DECAY parity 28,980,516, got {full_params}"

    small = GrowableLlamaDecay(n_layers=3, ff=444, d=384, n_heads=6, vocab=50257)
    small.eval()
    idx = torch.randint(0, 50257, (2, 16))
    y = torch.randint(0, 50257, (2, 16))
    with torch.no_grad():
        logits_before = small(idx)
        loss_before = F.cross_entropy(logits_before.view(-1, 50257), y.view(-1)).item()

    old_p, new_p = small.expand_one_way_active(target_layers=6, target_ff=888)
    after_params = sum(p.numel() for p in small.parameters())
    assert after_params == full_params, f"Expanded param mismatch: {after_params} != {full_params}"
    assert sum(p.numel() for p in old_p) + sum(p.numel() for p in new_p) == full_params
    assert {id(p) for p in old_p}.isdisjoint({id(p) for p in new_p})

    with torch.no_grad():
        logits_after = small(idx)
        loss_after = F.cross_entropy(logits_after.view(-1, 50257), y.view(-1)).item()

    assert torch.allclose(logits_before, logits_after, atol=1e-5), "Logits shifted at expansion!"
    assert abs(loss_after - loss_before) < 1e-6, f"Loss shock: {abs(loss_after - loss_before)}"


def test_step1_gradients_no_wakeup_saddle():
    torch.manual_seed(7)
    m = GrowableLlamaDecay(n_layers=3, ff=64, d=96, n_heads=3, vocab=256)
    old_p, new_p = m.expand_one_way_active(target_layers=6, target_ff=128)
    idx = torch.randint(0, 256, (2, 12))
    y = torch.randint(0, 256, (2, 12))
    loss = F.cross_entropy(m(idx).view(-1, 256), y.view(-1))
    loss.backward()
    # Outgoing weights of new branches MUST have non-zero gradients on step 1!
    nonzero_new = sum(1 for p in new_p if p.grad is not None and p.grad.abs().sum().item() > 0)
    assert nonzero_new >= 6, f"Expected immediate step-1 gradients on new outgoing weights, got {nonzero_new}"
