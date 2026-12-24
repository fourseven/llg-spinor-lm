"""Phase 3 Benchmark & Correctness Verification for Fused Triton SU(2) Kernels.

1. Exact forward & backward numerical check (FP32 and FP16) against PyTorch autograd
   for:
     - `triton_su2_quartic_attn` (q, k, v, rates, powers)
     - `triton_su2_spinor_step`  (q, H, omega, omega0, gamma)
     - `fast_episodic_copy_add`  (zero-vocab-alloc sparse scatter-add)
2. Micro-benchmark (ms & peak VRAM): Fused Triton vs Unfused PyTorch vs SDPA FlashAttention
   across sequence lengths T = 256, 512, 1024, 2048.
3. Full 20.5M-param Model Training Step Benchmark (fwd + bwd + AdamW step):
     - Unfused PyTorch 6A (Pure SU(2))
     - Fused Triton 6A    (Pure SU(2))
     - Modern Llama       (SDPA FlashAttention)
     - Unfused PyTorch 6B (SU(2) + 3-Tier)
     - Fused Triton 6B    (SU(2) + Fast 3-Tier)
     - Modern Llama 6C    (Llama + Fast 3-Tier)
"""
import json
import math
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from llg_spinor.triton_su2 import (
    
        HAS_TRITON,
        fast_episodic_copy_add,
        ref_su2_quartic_attn,
        ref_su2_spinor_step,
        triton_su2_quartic_attn,
        triton_su2_spinor_step,
    )
except ImportError:
    from triton_su2 import (
    
        HAS_TRITON,
        fast_episodic_copy_add,
        ref_su2_quartic_attn,
        ref_su2_spinor_step,
        triton_su2_quartic_attn,
        triton_su2_spinor_step,
    )

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(42)
if device.type == "cuda":
    import triton
    print(f"GPU: {torch.cuda.get_device_name(0)} | PyTorch {torch.__version__} | Triton {triton.__version__}")


# ==================== 1. Exactness Verification ====================
def verify_kernels():
    print("\n=== 1. Forward & Backward Numerical Exactness Check ===")
    results = {}

    for dtype_name, dtype, tol_fwd, tol_bwd in [
        ("fp32", torch.float32, 2e-4, 2e-3),
        ("fp16", torch.float16, 3e-3, 3e-2),
    ]:
        # --- Test A: triton_su2_quartic_attn ---
        B, H, T, D = 4, 6, 256, 48
        q0 = F.normalize(torch.randn(B, H, T, D, device=device, dtype=dtype), dim=-1)
        k0 = F.normalize(torch.randn(B, H, T, D, device=device, dtype=dtype), dim=-1)
        v0 = torch.randn(B, H, T, D, device=device, dtype=dtype)
        rates0 = torch.linspace(0.01, 0.5, H, device=device, dtype=torch.float32)
        powers0 = torch.tensor([1.5, 2.5, 3.5, 4.5, 6.0, 8.0], device=device, dtype=torch.float32)
        go = torch.randn_like(v0)

        q1, k1, v1, r1, p1 = [t.detach().clone().requires_grad_(True) for t in (q0, k0, v0, rates0, powers0)]
        q2, k2, v2, r2, p2 = [t.detach().clone().requires_grad_(True) for t in (q0, k0, v0, rates0, powers0)]

        out_ref = ref_su2_quartic_attn(q1, k1, v1, r1, p1)
        out_tri = triton_su2_quartic_attn(q2, k2, v2, r2, p2)
        out_ref.backward(go)
        out_tri.backward(go)

        diffs_attn = {
            "out": (out_ref.float() - out_tri.float()).abs().max().item(),
            "dq": (q1.grad.float() - q2.grad.float()).abs().max().item(),
            "dk": (k1.grad.float() - k2.grad.float()).abs().max().item(),
            "dv": (v1.grad.float() - v2.grad.float()).abs().max().item(),
            "drate_rel": ((r1.grad - r2.grad).abs().max() / (r1.grad.abs().max() + 1e-6)).item(),
            "dpow_rel": ((p1.grad - p2.grad).abs().max() / (p1.grad.abs().max() + 1e-6)).item(),
        }
        print(f"  [QuarticAttn {dtype_name}] { {k: round(v, 6) for k, v in diffs_attn.items()} }")
        assert diffs_attn["out"] < tol_fwd, f"QuarticAttn fwd diff too large: {diffs_attn}"
        assert diffs_attn["dq"] < tol_bwd and diffs_attn["dk"] < tol_bwd and diffs_attn["dv"] < tol_bwd, diffs_attn
        assert diffs_attn["drate_rel"] < 5e-3 and diffs_attn["dpow_rel"] < 5e-3, diffs_attn
        results[f"attn_{dtype_name}"] = diffs_attn

        # --- Test B: triton_su2_spinor_step ---
        B2, T2, S = 4, 256, 72
        qs0 = F.normalize(torch.randn(B2, T2, S, 4, device=device, dtype=dtype), dim=-1)
        Hs0 = torch.randn(B2, T2, S, 4, device=device, dtype=dtype)
        om0 = torch.randn(1, 1, S, 1, device=device, dtype=torch.float32)
        om00 = torch.randn(1, 1, S, 1, device=device, dtype=torch.float32)
        gam0 = F.softplus(torch.randn(1, 1, S, 1, device=device, dtype=torch.float32))
        gy = torch.randn_like(qs0)

        a1 = [t.detach().clone().requires_grad_(True) for t in (qs0, Hs0, om0, om00, gam0)]
        a2 = [t.detach().clone().requires_grad_(True) for t in (qs0, Hs0, om0, om00, gam0)]

        y_ref = ref_su2_spinor_step(*a1, dt=0.5)
        y_tri = triton_su2_spinor_step(*a2, dt=0.5)
        y_ref.backward(gy)
        y_tri.backward(gy)

        diffs_step = {
            "out": (y_ref.float() - y_tri.float()).abs().max().item(),
            "dq": (a1[0].grad.float() - a2[0].grad.float()).abs().max().item(),
            "dH": (a1[1].grad.float() - a2[1].grad.float()).abs().max().item(),
            "dom_rel": ((a1[2].grad - a2[2].grad).abs().max() / (a1[2].grad.abs().max() + 1e-6)).item(),
            "dom0_rel": ((a1[3].grad - a2[3].grad).abs().max() / (a1[3].grad.abs().max() + 1e-6)).item(),
            "dgam_rel": ((a1[4].grad - a2[4].grad).abs().max() / (a1[4].grad.abs().max() + 1e-6)).item(),
        }
        print(f"  [SpinorStep  {dtype_name}] { {k: round(v, 6) for k, v in diffs_step.items()} }")
        assert diffs_step["out"] < tol_fwd, diffs_step
        assert diffs_step["dq"] < tol_bwd and diffs_step["dH"] < tol_bwd, diffs_step
        assert diffs_step["dom_rel"] < 5e-3 and diffs_step["dom0_rel"] < 5e-3 and diffs_step["dgam_rel"] < 5e-3, diffs_step
        results[f"step_{dtype_name}"] = diffs_step

    # --- Test C: fast_episodic_copy_add ---
    B, T, V = 4, 128, 50257
    idx = torch.randint(0, 200, (B, T), device=device)  # high collision rate to stress duplicate aggregation!
    logits0 = torch.randn(B, T, V, device=device, dtype=torch.float32)
    probs_j = torch.rand(B, T, T - 1, device=device) * (torch.rand(B, T, T - 1, device=device) > 0.85)
    g_copy = torch.rand(B, T, 1, device=device)

    # Naive reference
    cd = torch.zeros(B, T, V, device=device)
    cd.scatter_add_(2, idx[:, 1:].unsqueeze(1).expand(B, T, T - 1), probs_j)
    out_naive = logits0 + g_copy * torch.log1p(20.0 * cd)
    out_fast = fast_episodic_copy_add(logits0, idx, probs_j, g_copy)
    copy_diff = (out_naive - out_fast).abs().max().item()
    print(f"  [FastEpisodicCopy] max_diff = {copy_diff:.2e}")
    assert copy_diff < 1e-5
    results["fast_copy_diff"] = copy_diff

    # --- Test D: Adversarial FP16 underflow (q.k=-0.8, p=8.0) & Irregular T fwd+bwd ---
    for T_adv in (1, 64):
        qa = torch.zeros(1, 1, T_adv, 48, device=device, dtype=torch.float16)
        ka = torch.zeros(1, 1, T_adv, 48, device=device, dtype=torch.float16)
        qa[..., 0] = 1.0; ka[..., 0] = -0.8; ka[..., 1] = 0.6
        va = torch.ones(1, 1, T_adv, 48, device=device, dtype=torch.float16)
        ra = torch.zeros(1, device=device); pa = torch.tensor([8.0], device=device)
        a1 = [t.clone().requires_grad_(True) for t in (qa, ka, va, ra, pa)]
        a2 = [t.clone().requires_grad_(True) for t in (qa, ka, va, ra, pa)]
        o1 = ref_su2_quartic_attn(*a1); o2 = triton_su2_quartic_attn(*a2)
        goa = torch.ones_like(o1); o1.backward(goa); o2.backward(goa)
        df = (o1.float() - o2.float()).abs().max().item()
        dv = (a1[2].grad.float() - a2[2].grad.float()).abs().max().item()
        assert df < 1e-3 and dv < 1e-3, (T_adv, df, dv)
        results[f"adv_underflow_T{T_adv}"] = {"fwd_diff": df, "dv_diff": dv}

    max_ir_fwd, max_ir_dq, max_ir_dk, max_ir_dv = 0.0, 0.0, 0.0, 0.0
    for T_ir in (1, 31, 32, 33, 63, 64, 65, 255, 257, 513):
        q0 = F.normalize(torch.randn(2, 6, T_ir, 48, device=device, dtype=torch.float32), dim=-1)
        k0 = F.normalize(torch.randn(2, 6, T_ir, 48, device=device, dtype=torch.float32), dim=-1)
        v0 = torch.randn(2, 6, T_ir, 48, device=device, dtype=torch.float32)
        r0 = torch.linspace(0.0, 0.4, 6, device=device)
        p0 = torch.tensor([1.5, 2.5, 3.5, 4.5, 6.0, 8.0], device=device)
        g0 = torch.randn_like(v0)
        a1 = [t.clone().requires_grad_(True) for t in (q0, k0, v0, r0, p0)]
        a2 = [t.clone().requires_grad_(True) for t in (q0, k0, v0, r0, p0)]
        o1 = ref_su2_quartic_attn(*a1); o2 = triton_su2_quartic_attn(*a2)
        o1.backward(g0); o2.backward(g0)
        max_ir_fwd = max(max_ir_fwd, (o1 - o2).abs().max().item())
        max_ir_dq = max(max_ir_dq, (a1[0].grad - a2[0].grad).abs().max().item())
        max_ir_dk = max(max_ir_dk, (a1[1].grad - a2[1].grad).abs().max().item())
        max_ir_dv = max(max_ir_dv, (a1[2].grad - a2[2].grad).abs().max().item())
    assert max_ir_fwd < 2e-4 and max_ir_dq < 2e-3 and max_ir_dk < 2e-3 and max_ir_dv < 2e-4
    results["irregular_T_fp32"] = {"fwd": max_ir_fwd, "dq": max_ir_dq, "dk": max_ir_dk, "dv": max_ir_dv}
    print(f"  [Irregular T=1..513 FP32 fwd+bwd] { {k: round(v, 6) for k, v in results['irregular_T_fp32'].items()} }")
    print("  ALL EXACTNESS CHECKS PASSED!")
    return results


# ==================== 2. Micro-Benchmark vs Seq Length ====================
def bench_fn(fn, warmup=10, iters=30):
    torch.cuda.reset_peak_memory_stats()
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000.0 / iters
    mem_mb = torch.cuda.max_memory_allocated() / 1e6
    return ms, mem_mb


def benchmark_attention_scaling():
    print("\n=== 2. Attention Fwd+Bwd Scaling (T = 256..2048, B=8, H=6, D=48, FP16) ===")
    seq_lens = [256, 512, 1024, 2048]
    out = {}
    for T in seq_lens:
        B, H, D = 8, 6, 48
        q = F.normalize(torch.randn(B, H, T, D, device=device, dtype=torch.float16), dim=-1).requires_grad_(True)
        k = F.normalize(torch.randn(B, H, T, D, device=device, dtype=torch.float16), dim=-1).requires_grad_(True)
        v = torch.randn(B, H, T, D, device=device, dtype=torch.float16, requires_grad=True)
        rates = torch.linspace(0.01, 0.5, H, device=device, dtype=torch.float32, requires_grad=True)
        powers = torch.full((H,), 4.0, device=device, dtype=torch.float32, requires_grad=True)
        go = torch.randn_like(v)

        def run_triton():
            q.grad = k.grad = v.grad = rates.grad = powers.grad = None
            y = triton_su2_quartic_attn(q, k, v, rates, powers)
            y.backward(go)

        def run_sdpa():
            q.grad = k.grad = v.grad = None
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            y.backward(go)

        def run_unfused():
            q.grad = k.grad = v.grad = rates.grad = powers.grad = None
            y = ref_su2_quartic_attn(q, k, v, rates, powers)
            y.backward(go)

        ms_tri, mem_tri = bench_fn(run_triton, warmup=6, iters=20)
        ms_tri_fwd, _ = bench_fn(lambda: triton_su2_quartic_attn(q, k, v, rates, powers), warmup=6, iters=20)
        ms_sdpa, mem_sdpa = bench_fn(run_sdpa, warmup=6, iters=20)
        ms_sdpa_fwd, _ = bench_fn(lambda: F.scaled_dot_product_attention(q, k, v, is_causal=True), warmup=6, iters=20)
        try:
            ms_ref, mem_ref = bench_fn(run_unfused, warmup=4, iters=12)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            ms_ref, mem_ref = None, None

        out[T] = {
            "triton_ms": round(ms_tri, 2), "triton_fwd_ms": round(ms_tri_fwd, 2), "triton_mb": round(mem_tri, 1),
            "sdpa_ms": round(ms_sdpa, 2), "sdpa_fwd_ms": round(ms_sdpa_fwd, 2), "sdpa_mb": round(mem_sdpa, 1),
            "unfused_ms": round(ms_ref, 2) if ms_ref else None,
            "unfused_mb": round(mem_ref, 1) if mem_ref else None,
            "speedup_vs_unfused": round(ms_ref / ms_tri, 2) if ms_ref else None,
            "ratio_vs_sdpa": round(ms_tri / ms_sdpa, 2),
        }
        print(
            f"  T={T:4d} | Unfused: {str(out[T]['unfused_ms']):>6s}ms ({str(out[T]['unfused_mb']):>6s}MB) "
            f"| Triton SU(2): {ms_tri:6.2f}ms (fwd {ms_tri_fwd:5.2f}ms, {mem_tri:5.1f}MB) "
            f"| SDPA: {ms_sdpa:6.2f}ms (fwd {ms_sdpa_fwd:5.2f}ms, {mem_sdpa:5.1f}MB) "
            f"| vs Unfused: {out[T]['speedup_vs_unfused']}x"
        )
    return out


# ==================== 3. Full 20.5M-Param Model Step Benchmark ====================
def precompute_rope_2d(seq_len, n_pairs, base=10000.0, device=None):
    inv_freq = 1.0 / (base ** (torch.arange(0, n_pairs, device=device).float() / n_pairs))
    t = torch.arange(seq_len, device=device).float()
    freqs = torch.outer(t, inv_freq)
    return torch.cos(freqs), torch.sin(freqs)


def apply_su2_spinor_rope(x, cos, sin):
    B, H, T, Dh = x.shape
    hs = Dh // 4
    s4 = x.view(B, H, T, hs, 4)
    c = cos[:T].view(1, 1, T, hs).to(x.dtype)
    s = sin[:T].view(1, 1, T, hs).to(x.dtype)
    q0, q1, q2, q3 = s4.unbind(-1)
    return torch.stack([q0 * c - q3 * s, q1 * c + q2 * s, q2 * c - q1 * s, q3 * c + q0 * s], dim=-1).view(B, H, T, Dh)


def apply_standard_rope(x, cos, sin):
    T = x.size(2)
    c = cos[:T].view(1, 1, T, -1).to(x.dtype)
    s = sin[:T].view(1, 1, T, -1).to(x.dtype)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1).flatten(-2)


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps
    def forward(self, x):
        return x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps).to(x.dtype) * self.weight


class SwiGLU(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.w12 = nn.Linear(d, 2 * h, bias=False)
        self.w3 = nn.Linear(h, d, bias=False)
    def forward(self, x):
        x1, x2 = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(x1) * x2)


class SlowGlialBath(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.raw_decay = nn.Parameter(torch.linspace(-3.5, -0.5, d_model))
        self.proj = nn.Linear(d_model, d_model, bias=False)
    def forward(self, h):
        B, T, D = h.shape
        pos = torch.arange(T, device=h.device, dtype=torch.float32)
        dist = (pos[:, None] - pos[None, :]).clamp(min=0)
        causal = torch.tril(torch.ones(T, T, device=h.device, dtype=torch.float32))
        G = 8
        dg = D // G
        rates = F.softplus(self.raw_decay.view(G, dg).mean(dim=-1)).view(1, G, 1, 1) * 0.25
        W = torch.exp(-rates * dist.view(1, 1, T, T)) * causal.view(1, 1, T, T)
        W = W / (W.sum(dim=-1, keepdim=True) + 1e-6)
        hg = h.float().view(B, T, G, dg).transpose(1, 2)
        bath = torch.matmul(W, hg).transpose(1, 2).contiguous().view(B, T, D).to(h.dtype)
        return self.proj(bath)


class ThreeTierMem(nn.Module):
    def __init__(self, d_model, vocab_size, fast_copy=True):
        super().__init__()
        self.vocab_size = vocab_size
        self.n_buckets = 65536
        self.fast_copy = fast_copy
        self.hash_table = nn.Embedding(self.n_buckets, 128)
        self.hash_to_d = nn.Linear(128, d_model, bias=False)
        self.gate_hash = nn.Linear(d_model, 1)
        self.gate_copy = nn.Linear(d_model, 1)
        self.ngram_weights = nn.Parameter(torch.tensor([0.5, 2.0, 4.0]))
        self.raw_copy_decay = nn.Parameter(torch.tensor(-3.0))
        self.glial = SlowGlialBath(d_model)

    def _probs_j(self, idx):
        B, T = idx.shape
        strict_causal = torch.tril(torch.ones(T, T, device=idx.device, dtype=torch.bool), diagonal=-1)
        eq1 = (idx.unsqueeze(2) == idx.unsqueeze(1)) & strict_causal.unsqueeze(0)
        eq1_s = F.pad(eq1[:, :-1, :-1], (1, 0, 1, 0), value=False)
        eq2 = eq1 & eq1_s
        eq2_s = F.pad(eq2[:, :-1, :-1], (1, 0, 1, 0), value=False)
        eq3 = eq2 & eq2_s
        w1, w2, w3 = F.softplus(self.ngram_weights)
        pos = torch.arange(T, device=idx.device, dtype=torch.float32)
        dist = (pos[:, None] - pos[None, :]).clamp(min=0)
        decay = torch.exp(-F.softplus(self.raw_copy_decay) * dist).unsqueeze(0)
        scores = (w1 * eq1.float() + w2 * eq2.float() + w3 * eq3.float()) * decay
        scores[:, :, -1] = 0.0
        return scores[:, :, :-1] / (scores.sum(dim=-1, keepdim=True) + 1.0)

    def enrich_and_add_copy(self, idx, h, lm_head, norm_f):
        B, T = idx.shape
        x0 = idx.long()
        x1 = F.pad(x0, (1, 0), value=0)[:, :T]
        x2 = F.pad(x0, (2, 0), value=0)[:, :T]
        mask = self.n_buckets - 1
        h2 = ((x0 * 2654435761) ^ (x1 * 2246822519)) & mask
        h3 = ((h2 * 3266489917) ^ (x2 * 668265263)) & mask
        mem_vec = self.hash_to_d(0.5 * (self.hash_table(h2) + self.hash_table(h3)))
        g = torch.sigmoid(self.gate_hash(h))
        h_en = h + g * mem_vec + self.glial(h)
        logits = lm_head(norm_f(h_en))
        g_copy = F.softplus(self.gate_copy(h))
        probs_j = self._probs_j(idx)
        if self.fast_copy:
            return fast_episodic_copy_add(logits, idx, probs_j, g_copy)
        B, T = idx.shape
        cd = torch.zeros(B, T, self.vocab_size, device=idx.device, dtype=torch.float32)
        cd.scatter_add_(2, idx[:, 1:].unsqueeze(1).expand(B, T, T - 1), probs_j)
        return logits + g_copy * torch.log1p(20.0 * cd).to(logits.dtype)


class SU2Block(nn.Module):
    def __init__(self, d_model, n_heads, swiglu_h, use_triton=True):
        super().__init__()
        self.d_model = d_model
        self.n_spinors = d_model // 4
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.use_triton = use_triton
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.raw_decay = nn.Parameter(torch.linspace(-5.5, 0.0, n_heads))
        self.raw_power = nn.Parameter(torch.log(torch.expm1(torch.tensor([0.5, 1.5, 2.5, 3.5, 5.0, 7.0][:n_heads]))))
        self.H_bias = nn.Parameter(torch.zeros(1, 1, self.n_spinors, 4))
        self.raw_gamma1 = nn.Parameter(torch.full((1, 1, self.n_spinors, 1), 0.55))
        self.omega1 = nn.Parameter(torch.ones(1, 1, self.n_spinors, 1))
        self.omega0_1 = nn.Parameter(torch.zeros(1, 1, self.n_spinors, 1))
        self.sf_w12 = nn.Linear(d_model, 2 * swiglu_h, bias=False)
        self.sf_w3 = nn.Linear(swiglu_h, d_model, bias=False)
        self.raw_gamma2 = nn.Parameter(torch.full((1, 1, self.n_spinors, 1), 0.55))
        self.omega2 = nn.Parameter(torch.ones(1, 1, self.n_spinors, 1))
        self.omega0_2 = nn.Parameter(torch.zeros(1, 1, self.n_spinors, 1))

    def forward(self, q_state, cos, sin):
        B, T, S, _ = q_state.shape
        D = self.d_model
        q, k, v = self.qkv(q_state.view(B, T, D)).chunk(3, dim=-1)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        q = apply_su2_spinor_rope(F.normalize(q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2), dim=-1), cos, sin).to(v.dtype)
        k = apply_su2_spinor_rope(F.normalize(k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2), dim=-1), cos, sin).to(v.dtype)
        rates = F.softplus(self.raw_decay)
        powers = 1.0 + F.softplus(self.raw_power)
        attn_fn = triton_su2_quartic_attn if self.use_triton else ref_su2_quartic_attn
        step_fn = triton_su2_spinor_step if self.use_triton else ref_su2_spinor_step
        out = attn_fn(q, k, v, rates, powers)
        H_eff = self.proj(out.transpose(1, 2).contiguous().view(B, T, D)).view(B, T, S, 4) + self.H_bias
        q_state = step_fn(q_state, H_eff, self.omega1, self.omega0_1, F.softplus(self.raw_gamma1), 0.5)
        x1, x2 = self.sf_w12(q_state.view(B, T, D)).chunk(2, dim=-1)
        H_loc = self.sf_w3(F.silu(x1) * x2).view(B, T, S, 4)
        return step_fn(q_state, H_loc, self.omega2, self.omega0_2, F.softplus(self.raw_gamma2), 0.5)


class LlamaBlock(nn.Module):
    def __init__(self, d_model, n_heads, swiglu_h):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = RMSNorm(d_model)
        self.mlp = SwiGLU(d_model, swiglu_h)

    def forward(self, x, cos, sin):
        B, T, D = x.shape
        q, k, v = self.qkv(self.norm1(x)).chunk(3, dim=-1)
        q = apply_standard_rope(q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2), cos, sin)
        k = apply_standard_rope(k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2), cos, sin)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(out.transpose(1, 2).contiguous().view(B, T, D))
        return x + self.mlp(self.norm2(x))


class BenchLM(nn.Module):
    def __init__(self, vocab=50257, T=256, d=288, H=6, L=6, arch="su2", use_triton=True, use_3tier=False, fast_copy=True):
        super().__init__()
        self.arch = arch
        self.use_3tier = use_3tier
        self.d = d
        self.S = d // 4
        self.tok_emb = nn.Embedding(vocab, d)
        sw = int(round((8.0 / 3.0) * d / 16) * 16)
        if arch == "su2":
            self.blocks = nn.ModuleList([SU2Block(d, H, sw, use_triton=use_triton) for _ in range(L)])
            cos, sin = precompute_rope_2d(T, (d // H) // 4)
        else:
            self.blocks = nn.ModuleList([LlamaBlock(d, H, sw) for _ in range(L)])
            cos, sin = precompute_rope_2d(T, (d // H) // 2)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        if use_3tier:
            self.mem = ThreeTierMem(d, vocab, fast_copy=fast_copy)
        self.norm_f = RMSNorm(d)
        self.lm_head = nn.Linear(d, vocab, bias=False)
        self.lm_head.weight = self.tok_emb.weight

    def forward(self, idx, targets):
        B, T = idx.shape
        x = self.tok_emb(idx)
        if self.arch == "su2":
            q = F.normalize(x.view(B, T, self.S, 4), dim=-1, eps=1e-6)
            for blk in self.blocks:
                q = blk(q, self.cos, self.sin)
            h = q.view(B, T, self.d)
        else:
            for blk in self.blocks:
                x = blk(x, self.cos, self.sin)
            h = x
        if self.use_3tier:
            logits = self.mem.enrich_and_add_copy(idx, h, self.lm_head, self.norm_f)
        else:
            logits = self.lm_head(self.norm_f(h))
        return F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))


def benchmark_full_models():
    print("\n=== 3. Full 20.5M-Param Training Throughput (B=32, T=256, FP16 AMP + AdamW) ===")
    B, T = 32, 256
    x = torch.randint(0, 50257, (B, T), device=device)
    y = torch.randint(0, 50257, (B, T), device=device)
    configs = [
        ("6A Unfused PyTorch SU(2)", dict(arch="su2", use_triton=False, use_3tier=False)),
        ("6A Fused Triton SU(2)",    dict(arch="su2", use_triton=True,  use_3tier=False)),
        ("R4 Modern Llama (SDPA)",   dict(arch="llama", use_triton=False, use_3tier=False)),
        ("6B Unfused SU(2)+3-Tier",  dict(arch="su2", use_triton=False, use_3tier=True, fast_copy=False)),
        ("6B Fused Triton SU(2)+Fast 3-Tier", dict(arch="su2", use_triton=True, use_3tier=True, fast_copy=True)),
        ("6C Llama + Fast 3-Tier",   dict(arch="llama", use_triton=False, use_3tier=True, fast_copy=True)),
    ]
    res = {}
    for name, cfg in configs:
        torch.cuda.empty_cache()
        m = BenchLM(T=T, **cfg).to(device)
        opt = torch.optim.AdamW(m.parameters(), lr=6e-4)
        scaler = torch.amp.GradScaler("cuda")

        def step():
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                loss = m(x, y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()

        ms, mem_mb = bench_fn(step, warmup=5, iters=20)
        ktok_s = (B * T) / (ms / 1000.0) / 1e3
        res[name] = {"ms_per_step": round(ms, 1), "k_tok_per_s": round(ktok_s, 1), "peak_mb": round(mem_mb, 0)}
        print(f"  {name:34s} | {ms:6.1f} ms/step | {ktok_s:5.1f}k tok/s | peak {mem_mb:6.0f} MB")
        del m, opt
    return res


if __name__ == "__main__":
    assert HAS_TRITON and device.type == "cuda", "Requires CUDA + Triton"
    exact = verify_kernels()
    attn_scaling = benchmark_attention_scaling()
    full_models = benchmark_full_models()

    # Plot benchmark results
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.2))

    # Left: Attention fwd+bwd latency across T=256..2048
    Ts = [256, 512, 1024, 2048]
    u_ms = [attn_scaling[t]["unfused_ms"] if attn_scaling[t]["unfused_ms"] is not None else np.nan for t in Ts]
    t_ms = [attn_scaling[t]["triton_ms"] for t in Ts]
    s_ms = [attn_scaling[t]["sdpa_ms"] for t in Ts]
    axes[0].plot(Ts, u_ms, marker="s", linewidth=2, color="tab:gray", label="Unfused PyTorch Power-Law SU(2)")
    axes[0].plot(Ts, t_ms, marker="o", linewidth=2.5, color="tab:red", label="Fused Triton Power-Law SU(2)")
    axes[0].plot(Ts, s_ms, marker="^", linewidth=2, linestyle="--", color="tab:blue", label="PyTorch Causal SDPA (Llama-style)")
    axes[0].set_title("Attention Fwd+Bwd Latency vs Context Length (T4, FP16)")
    axes[0].set_xlabel("Sequence Length T")
    axes[0].set_ylabel("Latency (ms, lower is better)")
    axes[0].set_xticks(Ts)
    axes[0].legend(fontsize=8.5)
    axes[0].grid(alpha=0.3)

    # Right: Full 20.5M Model Training Throughput (k tok/s)
    names = list(full_models.keys())
    short_names = [
        "6A Unfused\nSU(2)",
        "6A Triton\nSU(2)",
        "R4 Llama\n(SDPA)",
        "6B Unfused\nSU(2)+3T",
        "6B Triton\nSU(2)+3T",
        "6C Llama\n+Fast 3T",
    ]
    speeds = [full_models[n]["k_tok_per_s"] for n in names]
    colors = ["#999999", "#17becf", "#1f77b4", "#c77c7c", "#d62728", "#9467bd"]
    bars = axes[1].bar(short_names, speeds, color=colors, alpha=0.92)
    axes[1].set_title("Synthetic 20.5M-Param Training Step Throughput (B=32, T=256, T4)")
    axes[1].set_ylabel("Throughput (k tok/s, higher is better)")
    axes[1].grid(axis="y", alpha=0.3)
    for bar, v in zip(bars, speeds):
        axes[1].text(bar.get_x() + bar.get_width() / 2, v + 0.25, f"{v:.1f}k", ha="center", va="bottom", fontsize=9, fontweight="bold")

    plt.tight_layout()
    plt.savefig("triton_bench.png", dpi=150, bbox_inches="tight")
    plt.close()

    Path("triton_bench.json").write_text(json.dumps({
        "exactness": exact,
        "attn_scaling": attn_scaling,
        "full_models": full_models,
    }, indent=2))
    print("TRITON_BENCH_DONE")
