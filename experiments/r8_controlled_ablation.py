"""Round 8: Controlled 2x2 Length-Extrapolation Isolation & Strictly Causal W2A4 Quantization.

Addresses every methodological confound identified in adversarial peer review:
  0. Automated CUDA verification gate:
     - Adversarial FP16 underflow test (q.k = -0.8, p = 8.0, s = 1e-8)
     - Irregular sequence lengths T in {1, 31, 32, 33, 63, 64, 65, 255, 257, 513}
     - Strict prefix-invariance & batch-independence tests under W2A4 (assert diff == 0.0)
     - Single-token (T=1) forward shape test
  1. Exp 8A — 2x2 Length-Extrapolation Isolation (ctx=256 -> 512 -> 1024 -> 2048):
     Trains 4 matched models (20.57M neural / 28.96M total, identical Fast 3-Tier Memory)
     on the EXACT SAME 1,500 precomputed training batches (12.288M sampled tokens from the
     first ~15M WikiText-103 training tokens, forced FP16 AMP):
       - M1: SU(2) + Learned Distance Decay + 3-Tier
       - M2: SU(2) No Distance Decay (r=0)  + 3-Tier
       - M3: Llama-style + Learned Distance Decay (-r_h * dist) + 3-Tier
       - M4: Llama-style Vanilla RoPE (No Decay) + 3-Tier
     Evaluates all 4 zero-shot on the EXACT SAME 80 fixed target spans (20,480 identical
     target token predictions) given prefix lengths T = 256, 512, 1024, 2048 (eliminating
     validation window-content confounds!).
  2. Exp 8B — Strictly Causal Block-Linear Fake-Quantization (20.6% of total params):
     - Per-token activation scaling: scale = amax(dim=-1, keepdim=True) / qmax (zero leakage!)
     - Measures actual max/RMS on every quantized QLinear input (qkv, proj, ffn_in, ffn_swiglu_mid)
     - Post-hoc ladder (FP16, W8A8, W4A8, W4A4, W2A4) on 35 fixed validation batches
     - Paired 250-step W2A4 QAT vs paired 250-step FP16 continuation control (exact same
       precomputed 250 batches & exact same 35 validation batches).
"""
import copy
import json
import math
import subprocess
import sys
import time
from pathlib import Path

for pkg in ("tiktoken", "datasets"):
    try:
        __import__(pkg)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tiktoken
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset

try:
    from llg_spinor.triton_su2 import (
        HAS_TRITON,
        fast_episodic_copy_add,
        ref_su2_quartic_attn,
        triton_su2_quartic_attn,
        triton_su2_spinor_step,
    )
except ImportError:
    from triton_su2 import (
        HAS_TRITON,
        fast_episodic_copy_add,
        ref_su2_quartic_attn,
        triton_su2_quartic_attn,
        triton_su2_spinor_step,
    )

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if device.type == "cuda":
    torch.set_float32_matmul_precision("high")


# ==================== Strictly Causal Block-Linear Fake Quantization ====================
def fake_quant_weight(w: torch.Tensor, bits: int) -> torch.Tensor:
    if bits >= 16:
        return w
    wf = w.float()
    if bits == 2:
        # Ternary {-1, 0, +1} per-output-channel symmetric scale (1.5 * mean(|w|))
        scale = (1.5 * wf.abs().mean(dim=-1, keepdim=True)).clamp(min=1e-6)
        q = (wf / scale).round().clamp(-1.0, 1.0) * scale
    else:
        qmax = (1 << (bits - 1)) - 1
        scale = (wf.abs().amax(dim=-1, keepdim=True) / qmax).clamp(min=1e-6)
        q = (wf / scale).round().clamp(-qmax, qmax) * scale
    return (wf + (q - wf).detach()).to(w.dtype)


def fake_quant_act_causal(x: torch.Tensor, bits: int) -> torch.Tensor:
    """Strictly causal per-token symmetric activation fake-quantization.
    Scales independently per (batch, token) vector along dim=-1: zero cross-position
    and zero cross-batch dependence.
    """
    if bits >= 16:
        return x
    xf = x.float()
    qmax = (1 << (bits - 1)) - 1
    scale = (xf.abs().amax(dim=-1, keepdim=True) / qmax).clamp(min=1e-6)
    q = (xf / scale).round().clamp(-qmax, qmax) * scale
    return (xf + (q - xf).detach()).to(x.dtype)


class CausalQLinear(nn.Linear):
    def __init__(self, in_features, out_features, bias=False, tag="lin"):
        super().__init__(in_features, out_features, bias=bias)
        self.w_bits = 16
        self.a_bits = 16
        self.tag = tag
        self.record_act_ratio = False
        self.last_max_rms = None

    def forward(self, x):
        if self.record_act_ratio:
            xf = x.detach().float()
            self.last_max_rms = float(xf.abs().max().item() / max(xf.pow(2).mean().sqrt().item(), 1e-6))
        xq = fake_quant_act_causal(x, self.a_bits)
        wq = fake_quant_weight(self.weight, self.w_bits)
        return F.linear(xq, wq, self.bias)


def set_quant_mode(model: nn.Module, w_bits: int, a_bits: int):
    for m in model.modules():
        if isinstance(m, CausalQLinear):
            m.w_bits = w_bits
            m.a_bits = a_bits


def measure_qlinear_input_outliers(model: nn.Module, x_batch: torch.Tensor) -> dict:
    for m in model.modules():
        if isinstance(m, CausalQLinear):
            m.record_act_ratio = True
    model.eval()
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
        model(x_batch)
    by_tag = {}
    for m in model.modules():
        if isinstance(m, CausalQLinear):
            m.record_act_ratio = False
            by_tag.setdefault(m.tag, []).append(m.last_max_rms)
    return {k: round(float(np.mean(v)), 2) for k, v in by_tag.items()}


# ==================== Model Components ====================
def precompute_rope_2d(seq_len: int, n_pairs: int, base: float = 10000.0, dev=None):
    inv_freq = 1.0 / (base ** (torch.arange(0, n_pairs, device=dev).float() / n_pairs))
    t = torch.arange(seq_len, device=dev).float()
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
    def __init__(self, d_model: int, hidden_dim: int):
        super().__init__()
        self.w12 = CausalQLinear(d_model, 2 * hidden_dim, bias=False, tag="ffn_in")
        self.w3 = CausalQLinear(hidden_dim, d_model, bias=False, tag="ffn_swiglu_mid")

    def forward(self, x):
        x1, x2 = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(x1) * x2)


class SlowGlialBath(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.raw_decay = nn.Parameter(torch.linspace(-3.5, -0.5, d_model))
        self.proj = nn.Linear(d_model, d_model, bias=False)
        nn.init.normal_(self.proj.weight, std=0.01)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        B, T, D = h.shape
        G = 8
        dg = D // G
        rates = F.softplus(self.raw_decay.view(G, dg).mean(dim=-1)) * 0.25
        if T <= 512:
            pos = torch.arange(T, device=h.device, dtype=torch.float32)
            dist = (pos[:, None] - pos[None, :]).clamp(min=0)
            causal = torch.tril(torch.ones(T, T, device=h.device, dtype=torch.float32))
            W = torch.exp(-rates.view(1, G, 1, 1) * dist.view(1, 1, T, T)) * causal.view(1, 1, T, T)
            W = W / (W.sum(dim=-1, keepdim=True) + 1e-6)
            hg = h.float().view(B, T, G, dg).transpose(1, 2)
            bath = torch.matmul(W, hg).transpose(1, 2).contiguous().view(B, T, D).to(h.dtype)
        else:
            alphas = torch.exp(-rates).view(1, G, 1)
            hg = h.float().view(B, T, G, dg)
            outs = []
            state = torch.zeros(B, G, dg, device=h.device, dtype=torch.float32)
            norm = torch.zeros(1, G, 1, device=h.device, dtype=torch.float32)
            for t in range(T):
                state = alphas * state + hg[:, t]
                norm = alphas * norm + 1.0
                outs.append(state / (norm + 1e-6))
            bath = torch.stack(outs, dim=1).view(B, T, D).to(h.dtype)
        return self.proj(bath)


class FastThreeTierMemory(nn.Module):
    def __init__(self, d_model: int, vocab_size: int, n_buckets: int = 65536, hash_dim: int = 128):
        super().__init__()
        self.vocab_size = vocab_size
        self.n_buckets = n_buckets
        self.hash_table = nn.Embedding(n_buckets, hash_dim)
        nn.init.normal_(self.hash_table.weight, std=0.02)
        self.hash_to_d = nn.Linear(hash_dim, d_model, bias=False)
        nn.init.normal_(self.hash_to_d.weight, std=0.02)
        self.gate_hash = nn.Linear(d_model, 1, bias=True)
        nn.init.zeros_(self.gate_hash.weight); nn.init.constant_(self.gate_hash.bias, 0.0)
        self.gate_copy = nn.Linear(d_model, 1, bias=True)
        nn.init.zeros_(self.gate_copy.weight); nn.init.constant_(self.gate_copy.bias, -1.0)
        self.ngram_weights = nn.Parameter(torch.tensor([0.5, 2.0, 4.0]))
        self.raw_copy_decay = nn.Parameter(torch.tensor(-3.0))
        self.glial = SlowGlialBath(d_model)

    def _probs_j(self, idx: torch.Tensor) -> torch.Tensor:
        B, T = idx.shape
        if T <= 1:
            return torch.zeros((B, T, 0), device=idx.device, dtype=torch.float32)
        strict_causal = torch.tril(torch.ones(T, T, device=idx.device, dtype=torch.bool), diagonal=-1)
        eq1 = (idx.unsqueeze(2) == idx.unsqueeze(1)) & strict_causal.unsqueeze(0)
        eq2 = eq1 & F.pad(eq1[:, :-1, :-1], (1, 0, 1, 0), value=False)
        eq3 = eq2 & F.pad(eq2[:, :-1, :-1], (1, 0, 1, 0), value=False)
        w1, w2, w3 = F.softplus(self.ngram_weights)
        pos = torch.arange(T, device=idx.device, dtype=torch.float32)
        dist = (pos[:, None] - pos[None, :]).clamp(min=0)
        decay = torch.exp(-F.softplus(self.raw_copy_decay) * dist).unsqueeze(0)
        scores = (w1 * eq1.float() + w2 * eq2.float() + w3 * eq3.float()) * decay
        scores[:, :, -1] = 0.0
        return scores[:, :, :-1] / (scores.sum(dim=-1, keepdim=True) + 1.0)

    def enrich_and_add_copy(self, idx: torch.Tensor, h: torch.Tensor, lm_head, norm_f):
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
        return fast_episodic_copy_add(logits, idx, probs_j, g_copy)


class SU2Block(nn.Module):
    def __init__(self, d_model: int, n_heads: int, swiglu_hidden: int, use_decay: bool = True, dt: float = 0.5):
        super().__init__()
        self.d_model = d_model
        self.n_spinors = d_model // 4
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.use_decay = use_decay
        self.dt = dt

        self.qkv = CausalQLinear(d_model, 3 * d_model, bias=False, tag="qkv")
        self.proj = CausalQLinear(d_model, d_model, bias=False, tag="proj")
        if use_decay:
            self.raw_decay = nn.Parameter(torch.linspace(-5.5, 0.0, n_heads))
        else:
            self.register_buffer("zero_rates", torch.zeros(n_heads))
        init_p = torch.tensor([0.5, 1.5, 2.5, 3.5, 5.0, 7.0][:n_heads])
        self.raw_power = nn.Parameter(torch.log(torch.expm1(init_p)))

        self.H_bias = nn.Parameter(torch.zeros(1, 1, self.n_spinors, 4))
        self.raw_gamma1 = nn.Parameter(torch.full((1, 1, self.n_spinors, 1), 0.55))
        s1 = torch.sign(torch.randn(1, 1, self.n_spinors, 1)); s1[s1 == 0] = 1.0
        self.omega1 = nn.Parameter(1.2 * s1)
        self.omega0_1 = nn.Parameter(0.5 * torch.randn(1, 1, self.n_spinors, 1))

        # SwiGLU-generated local spinor field (drives norm-preserving quaternion update, no additive FFN residual)
        self.sf_w12 = CausalQLinear(d_model, 2 * swiglu_hidden, bias=False, tag="ffn_in")
        self.sf_w3 = CausalQLinear(swiglu_hidden, d_model, bias=False, tag="ffn_swiglu_mid")
        self.raw_gamma2 = nn.Parameter(torch.full((1, 1, self.n_spinors, 1), 0.55))
        s2 = torch.sign(torch.randn(1, 1, self.n_spinors, 1)); s2[s2 == 0] = 1.0
        self.omega2 = nn.Parameter(1.2 * s2)
        self.omega0_2 = nn.Parameter(0.5 * torch.randn(1, 1, self.n_spinors, 1))

    def forward(self, q_state, cos, sin):
        B, T, S, _ = q_state.shape
        D = self.d_model
        q, k, v = self.qkv(q_state.view(B, T, D)).chunk(3, dim=-1)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        q = apply_su2_spinor_rope(F.normalize(q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2), dim=-1), cos, sin).to(v.dtype)
        k = apply_su2_spinor_rope(F.normalize(k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2), dim=-1), cos, sin).to(v.dtype)

        rates = F.softplus(self.raw_decay) if self.use_decay else self.zero_rates
        powers = 1.0 + F.softplus(self.raw_power)
        out = triton_su2_quartic_attn(q, k, v, rates, powers)

        H_eff = self.proj(out.transpose(1, 2).contiguous().view(B, T, D)).view(B, T, S, 4) + self.H_bias
        q_state = triton_su2_spinor_step(
            q_state, H_eff, self.omega1, self.omega0_1, F.softplus(self.raw_gamma1), self.dt
        )
        x1, x2 = self.sf_w12(q_state.view(B, T, D)).chunk(2, dim=-1)
        H_loc = self.sf_w3(F.silu(x1) * x2).view(B, T, S, 4)
        return triton_su2_spinor_step(
            q_state, H_loc, self.omega2, self.omega0_2, F.softplus(self.raw_gamma2), self.dt
        )


class LlamaBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, swiglu_hidden: int, use_decay: bool = False):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.use_decay = use_decay
        self.norm1 = RMSNorm(d_model)
        self.qkv = CausalQLinear(d_model, 3 * d_model, bias=False, tag="qkv")
        self.proj = CausalQLinear(d_model, d_model, bias=False, tag="proj")
        if use_decay:
            # Exact same learned per-head distance decay init as SU(2) (ALiBi-style log-score bias)
            self.raw_decay = nn.Parameter(torch.linspace(-5.5, 0.0, n_heads))
        self.norm2 = RMSNorm(d_model)
        self.mlp = SwiGLU(d_model, swiglu_hidden)

    def forward(self, x, cos, sin):
        B, T, D = x.shape
        q, k, v = self.qkv(self.norm1(x)).chunk(3, dim=-1)
        q = apply_standard_rope(q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2), cos, sin)
        k = apply_standard_rope(k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2), cos, sin)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        if self.use_decay:
            pos = torch.arange(T, device=x.device, dtype=torch.float32)
            dist = (pos[:, None] - pos[None, :]).clamp(min=0)
            rates = F.softplus(self.raw_decay).view(1, self.n_heads, 1, 1)
            bias = -rates * dist.view(1, 1, T, T)
            causal_mask = torch.triu(torch.full((T, T), float("-inf"), device=x.device, dtype=torch.float32), diagonal=1)
            attn_mask = (bias + causal_mask.view(1, 1, T, T)).to(q.dtype)
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=False)
        else:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(out.transpose(1, 2).contiguous().view(B, T, D))
        return x + self.mlp(self.norm2(x))


class Round8LM(nn.Module):
    def __init__(self, vocab_size, max_ctx, d_model, n_heads, n_layers, arch="su2", use_decay=True, use_3tier=True):
        super().__init__()
        self.arch = arch
        self.use_decay = use_decay
        self.use_3tier = use_3tier
        self.d_model = d_model
        self.n_spinors = d_model // 4
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        nn.init.normal_(self.tok_emb.weight, std=0.02)
        swiglu_h = int(round((8.0 / 3.0) * d_model / 16) * 16)
        if arch == "su2":
            self.blocks = nn.ModuleList([SU2Block(d_model, n_heads, swiglu_h, use_decay=use_decay) for _ in range(n_layers)])
            self.rope_pairs = (d_model // n_heads) // 4
        else:
            self.blocks = nn.ModuleList([LlamaBlock(d_model, n_heads, swiglu_h, use_decay=use_decay) for _ in range(n_layers)])
            self.rope_pairs = (d_model // n_heads) // 2
        cos, sin = precompute_rope_2d(max_ctx, self.rope_pairs)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        if use_3tier:
            self.memory = FastThreeTierMemory(d_model, vocab_size)
        self.norm_f = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

    def forward(self, idx, targets=None):
        B, T = idx.shape
        x = self.tok_emb(idx)
        if self.arch == "su2":
            q = F.normalize(x.view(B, T, self.n_spinors, 4), dim=-1, eps=1e-6)
            for blk in self.blocks:
                q = blk(q, self.rope_cos, self.rope_sin)
            h = q.view(B, T, self.d_model)
        else:
            for blk in self.blocks:
                x = blk(x, self.rope_cos, self.rope_sin)
            h = x
        if self.use_3tier:
            logits = self.memory.enrich_and_add_copy(idx, h, self.lm_head, self.norm_f)
        else:
            logits = self.lm_head(self.norm_f(h))
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1)) if targets is not None else None
        return logits, loss


# ==================== 0. Automated CUDA Verification Gate ====================
def run_verification_gate() -> dict:
    print("\n=== 0. Automated CUDA Verification Gate ===")
    gate = {}
    # A. Adversarial FP16 underflow counterexample (q.k = -0.8, p = 8.0, s = 1e-8)
    for T_test in (1, 64):
        B, H, D = 1, 1, 48
        q = torch.zeros(B, H, T_test, D, device=device, dtype=torch.float16)
        k = torch.zeros(B, H, T_test, D, device=device, dtype=torch.float16)
        q[..., 0] = 1.0
        k[..., 0] = -0.8
        k[..., 1] = 0.6  # ||k|| = 1, q.k = -0.8 -> sim = 0.1
        v = torch.ones(B, H, T_test, D, device=device, dtype=torch.float16)
        rates = torch.zeros(H, device=device, dtype=torch.float32)
        powers = torch.tensor([8.0], device=device, dtype=torch.float32)

        q1, k1, v1 = [t.clone().requires_grad_(True) for t in (q, k, v)]
        q2, k2, v2 = [t.clone().requires_grad_(True) for t in (q, k, v)]
        o_ref = ref_su2_quartic_attn(q1, k1, v1, rates, powers)
        o_tri = triton_su2_quartic_attn(q2, k2, v2, rates, powers)
        go = torch.ones_like(o_ref)
        o_ref.backward(go); o_tri.backward(go)
        fwd_diff = (o_ref.float() - o_tri.float()).abs().max().item()
        dv_diff = (v1.grad.float() - v2.grad.float()).abs().max().item()
        print(f"  [Adversarial FP16 underflow T={T_test:2d}] ref={o_ref[0,0,0,0].item():.6f}, tri={o_tri[0,0,0,0].item():.6f}, fwd_diff={fwd_diff:.2e}, dv_diff={dv_diff:.2e}")
        assert fwd_diff < 1e-3 and dv_diff < 1e-3, (fwd_diff, dv_diff)
        gate[f"underflow_T{T_test}"] = {"ref": round(o_ref[0,0,0,0].item(), 6), "tri": round(o_tri[0,0,0,0].item(), 6), "fwd_diff": fwd_diff, "dv_diff": dv_diff}

    # B. Irregular sequence lengths (FP32 IEEE & FP16)
    max_irreg_fp32, max_irreg_fp16 = 0.0, 0.0
    for T_ir in (1, 31, 32, 33, 63, 64, 65, 255, 257, 513):
        B, H, D = 2, 6, 48
        rates = torch.linspace(0.0, 0.4, H, device=device)
        powers = torch.tensor([1.5, 2.5, 3.5, 4.5, 6.0, 8.0], device=device)
        for dt_t, is_16 in [(torch.float32, False), (torch.float16, True)]:
            q0 = F.normalize(torch.randn(B, H, T_ir, D, device=device, dtype=dt_t), dim=-1)
            k0 = F.normalize(torch.randn(B, H, T_ir, D, device=device, dtype=dt_t), dim=-1)
            v0 = torch.randn(B, H, T_ir, D, device=device, dtype=dt_t)
            go = torch.randn_like(v0)
            a1 = [t.clone().requires_grad_(True) for t in (q0, k0, v0, rates, powers)]
            a2 = [t.clone().requires_grad_(True) for t in (q0, k0, v0, rates, powers)]
            o1 = ref_su2_quartic_attn(*a1); o2 = triton_su2_quartic_attn(*a2)
            o1.backward(go); o2.backward(go)
            df = (o1.float() - o2.float()).abs().max().item()
            if is_16:
                max_irreg_fp16 = max(max_irreg_fp16, df)
                assert df < 5e-3, f"FP16 T={T_ir} diff={df}"
            else:
                max_irreg_fp32 = max(max_irreg_fp32, df)
                assert df < 2e-4, f"FP32 T={T_ir} diff={df}"
    print(f"  [Irregular T=1..513] max_fp32_fwd_diff={max_irreg_fp32:.2e}, max_fp16_fwd_diff={max_irreg_fp16:.2e}")
    gate["irregular_T_max_fp32"] = max_irreg_fp32
    gate["irregular_T_max_fp16"] = max_irreg_fp16

    # C. GPU W2A4 causality (prefix invariance + batch independence) & T=1 shape
    for arch, ud in [("su2", True), ("llama", True), ("llama", False)]:
        m = Round8LM(50257, 64, 144, 6, 2, arch=arch, use_decay=ud, use_3tier=True).to(device).eval()
        o1, _ = m(torch.tensor([[42]], device=device))
        assert o1.shape == (1, 1, 50257)
        set_quant_mode(m, 2, 4)
        a = torch.randint(0, 1000, (2, 16), device=device)
        b = a.clone()
        b[:, 8:] = torch.randint(0, 1000, (2, 8), device=device)
        b[1, :8] = torch.randint(0, 1000, (8,), device=device)
        with torch.no_grad():
            la, _ = m(a); lb, _ = m(b)
        diff = (la[0, :8] - lb[0, :8]).abs().max().item()
        assert diff == 0.0, f"{arch}(decay={ud}) leaked under W2A4: {diff}"
    print("  [GPU Causality & T=1] ALL PASSED (prefix+batch diff = 0.0)!")
    gate["causal_w2a4_max_diff"] = 0.0
    return gate


# ==================== Main Controlled Ablation Runner ====================
if __name__ == "__main__":
    import triton
    env_info = {
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "pytorch": torch.__version__,
        "triton": triton.__version__,
        "cuda": torch.version.cuda,
        "flash_sdp_enabled": torch.backends.cuda.flash_sdp_enabled() if device.type == "cuda" else False,
        "mem_efficient_sdp_enabled": torch.backends.cuda.mem_efficient_sdp_enabled() if device.type == "cuda" else False,
    }
    print(f"ENV: {env_info}")
    gate_res = run_verification_gate()

    enc = tiktoken.get_encoding("gpt2")
    BPE_VOCAB = enc.n_vocab
    print("\nLoading WikiText-103...")
    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1")

    def tokenize_split(split_texts, max_tokens=None):
        chunks, total = [], 0
        for txt in split_texts:
            if not txt or txt.isspace():
                continue
            ids = enc.encode_ordinary(txt)
            if ids:
                chunks.extend(ids)
                total += len(ids)
                if max_tokens is not None and total >= max_tokens:
                    break
        return torch.tensor(chunks, dtype=torch.int32)

    train_bpe = tokenize_split(ds["train"]["text"], max_tokens=15_000_000)
    val_bpe = tokenize_split(ds["validation"]["text"], max_tokens=None)
    print(f"Tokenized | train={len(train_bpe):,} | val={len(val_bpe):,}")

    BLOCK, BS, STEPS, D_MODEL, N_HEADS, N_LAYERS = 256, 32, 1500, 288, 6, 6

    # Precompute IDENTICAL shared training batch start indices for ALL models (eliminates RNG drift!)
    g_data = torch.Generator().manual_seed(12345)
    train_starts = torch.randint(0, len(train_bpe) - BLOCK - 1, (STEPS, BS), generator=g_data)
    qat_starts = torch.randint(0, len(train_bpe) - BLOCK - 1, (250, BS), generator=g_data)

    # Precompute IDENTICAL 35 deterministic validation batches (35 * 32 * 256 = 286,720 tokens) for Exp 8B
    val_stride = max((len(val_bpe) - BLOCK - 2) // (35 * BS), 1)
    val_starts_256 = torch.tensor([(i * val_stride) % (len(val_bpe) - BLOCK - 1) for i in range(35 * BS)]).view(35, BS)

    # Precompute 80 FIXED target spans (length 256 each, all with >= 2048 prefix available!) for Exp 8A
    # Exact same 20,480 target token predictions scored under prefix lengths T = 256, 512, 1024, 2048!
    n_fixed_spans = 80
    span_len = 256
    span_stride = (len(val_bpe) - 2048 - 2) // n_fixed_spans
    fixed_target_ends = [2048 + i * span_stride for i in range(n_fixed_spans)]  # exclusive end of input window

    def make_batch_from_starts(src, starts_1d, block_len):
        x = torch.stack([src[int(i) : int(i) + block_len] for i in starts_1d]).long().to(device)
        y = torch.stack([src[int(i) + 1 : int(i) + block_len + 1] for i in starts_1d]).long().to(device)
        return x, y

    @torch.no_grad()
    def eval_fixed_256(model, n_batches=35):
        model.eval()
        losses = []
        for bi in range(n_batches):
            x, y = make_batch_from_starts(val_bpe, val_starts_256[bi], BLOCK)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                _, loss = model(x, y)
            losses.append(loss.item())
        model.train()
        return float(np.mean(losses))

    @torch.no_grad()
    def eval_fixed_target_length_sweep(model, lengths=(256, 512, 1024, 2048)):
        """Evaluates the EXACT SAME 20,480 target tokens (80 spans x 256 tokens) under
        varying prefix lengths T = 256, 512, 1024, 2048 (zero window-content confound!).
        Also reports full-window PPL on those same 80 windows.
        """
        model.eval()
        res = {"fixed_target_ppl": {}, "full_window_ppl": {}}
        for T_ctx in lengths:
            bs_eval = 16 if T_ctx == 256 else (8 if T_ctx == 512 else (4 if T_ctx == 1024 else 2))
            tgt_losses, full_losses = [], []
            for start_i in range(0, n_fixed_spans, bs_eval):
                ends = fixed_target_ends[start_i : start_i + bs_eval]
                xs = torch.stack([val_bpe[e - T_ctx : e] for e in ends]).long().to(device)
                ys = torch.stack([val_bpe[e - T_ctx + 1 : e + 1] for e in ends]).long().to(device)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    logits, full_loss = model(xs, ys)
                    # Score ONLY the exact same final 256 target positions across all T_ctx!
                    tgt_loss = F.cross_entropy(
                        logits[:, -span_len:].reshape(-1, logits.size(-1)),
                        ys[:, -span_len:].reshape(-1),
                    )
                tgt_losses.append(tgt_loss.item())
                full_losses.append(full_loss.item())
            res["fixed_target_ppl"][str(T_ctx)] = round(math.exp(min(float(np.mean(tgt_losses)), 20.0)), 2)
            res["full_window_ppl"][str(T_ctx)] = round(math.exp(min(float(np.mean(full_losses)), 20.0)), 2)
        model.train()
        return res

    def train_shared(model, name, starts_tensor, lr=6e-4, eval_every=500):
        model = model.to(device)
        steps = starts_tensor.size(0)
        hash_p = [p for n, p in model.named_parameters() if "hash_table" in n]
        core_p = [p for n, p in model.named_parameters() if "hash_table" not in n]
        groups = [{"params": core_p, "lr": lr, "weight_decay": 0.1}]
        if hash_p:
            groups.append({"params": hash_p, "lr": lr * 3.0, "weight_decay": 0.0})
        opt = torch.optim.AdamW(groups, betas=(0.9, 0.95))
        warmup = min(100, steps // 5)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt,
            lambda s: (s + 1) / warmup if s < warmup else 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (s - warmup) / max(steps - warmup, 1)))
        )
        scaler = torch.amp.GradScaler("cuda")
        hist = {"step": [], "val_ppl": []}
        t0 = time.time()
        print(f"\n=== Training {name} ({steps} shared batches) ===")
        for step in range(steps + 1):
            if step % eval_every == 0 or step == steps:
                vl = eval_fixed_256(model, n_batches=20)
                ppl = math.exp(min(vl, 20.0))
                hist["step"].append(step); hist["val_ppl"].append(round(ppl, 2))
                el = time.time() - t0
                print(f"  step {step:4d}/{steps} | val loss {vl:.3f} (ppl {ppl:6.1f}) | {el:5.1f}s")
                if step == steps:
                    break
            x, y = make_batch_from_starts(train_bpe, starts_tensor[step], BLOCK)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                _, loss = model(x, y)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
        return model, hist, round(time.time() - t0, 1)

    # =========================================================================
    # EXP 8A: 2x2 Length-Extrapolation Isolation (Fixed-Target Evaluation)
    # =========================================================================
    model_specs = [
        ("M1. SU(2) + Decay + 3T",       dict(arch="su2",   use_decay=True)),
        ("M2. SU(2) No-Decay + 3T",      dict(arch="su2",   use_decay=False)),
        ("M3. Llama + Decay + 3T",       dict(arch="llama", use_decay=True)),
        ("M4. Llama No-Decay (RoPE)+3T", dict(arch="llama", use_decay=False)),
    ]

    trained = {}
    exp8a_res = {}
    for name, cfg in model_specs:
        torch.manual_seed(42)
        m = Round8LM(BPE_VOCAB, 2048, D_MODEL, N_HEADS, N_LAYERS, use_3tier=True, **cfg)
        m, hist, wall_s = train_shared(m, name, train_starts, lr=6e-4, eval_every=500)
        sweep = eval_fixed_target_length_sweep(m)
        vl_256 = eval_fixed_256(m, n_batches=35)
        exp8a_res[name] = {
            "val_ppl_256_35b": round(math.exp(vl_256), 2),
            "wall_s": wall_s,
            "train_hist": hist,
            **sweep,
        }
        print(f"  [8A Fixed-Target PPL] {name:28s}: {sweep['fixed_target_ppl']} | Full: {sweep['full_window_ppl']}")
        # Keep M1, M3, M4 in memory for Exp 8B; free M2 immediately
        if name.startswith(("M1", "M3", "M4")):
            trained[name] = m
        else:
            del m
            torch.cuda.empty_cache()

    # =========================================================================
    # EXP 8B: Strictly Causal Per-Token Block-Linear Quantization + Paired QAT
    # =========================================================================
    print("\n================ EXP 8B: Strictly Causal Per-Token Block-Linear Quantization ================")
    x_probe, _ = make_batch_from_starts(val_bpe, val_starts_256[0], BLOCK)
    quant_ladder = [("FP16", 16, 16), ("W8A8", 8, 8), ("W4A8", 4, 8), ("W4A4", 4, 4), ("W2A4", 2, 4)]
    exp8b_res = {}

    for name in ("M1. SU(2) + Decay + 3T", "M3. Llama + Decay + 3T", "M4. Llama No-Decay (RoPE)+3T"):
        m = trained[name]
        outliers = measure_qlinear_input_outliers(m, x_probe)
        posthoc = {}
        for qlab, wb, ab in quant_ladder:
            set_quant_mode(m, wb, ab)
            vl = eval_fixed_256(m, n_batches=35)
            posthoc[qlab] = round(math.exp(min(vl, 20.0)), 2)
        set_quant_mode(m, 16, 16)
        print(f"  [{name}] QLinear input max/RMS: {outliers}")
        print(f"  [{name}] Causal Post-Hoc: {posthoc}")

        # Clone for paired 250-step FP16 continuation control vs paired 250-step W2A4 QAT!
        m_fp16_cont = copy.deepcopy(m)
        set_quant_mode(m_fp16_cont, 16, 16)
        m_fp16_cont, _, wall_cont = train_shared(m_fp16_cont, f"{name} [FP16 Cont]", qat_starts, lr=2e-4, eval_every=250)
        ppl_fp16_cont = round(math.exp(eval_fixed_256(m_fp16_cont, n_batches=35)), 2)
        del m_fp16_cont
        torch.cuda.empty_cache()

        set_quant_mode(m, 2, 4)
        m, _, wall_qat = train_shared(m, f"{name} [Causal W2A4 QAT]", qat_starts, lr=2e-4, eval_every=250)
        ppl_w2a4_qat = round(math.exp(eval_fixed_256(m, n_batches=35)), 2)
        print(f"  [8B FINAL {name}] FP16_base={posthoc['FP16']} | FP16_cont={ppl_fp16_cont} | Causal_W2A4_QAT={ppl_w2a4_qat} (delta vs cont: {ppl_w2a4_qat - ppl_fp16_cont:+.2f})")

        exp8b_res[name] = {
            "qlinear_input_max_rms": outliers,
            "causal_posthoc_ppl": posthoc,
            "fp16_cont_ppl": ppl_fp16_cont,
            "causal_w2a4_qat_ppl": ppl_w2a4_qat,
            "delta_vs_fp16_cont": round(ppl_w2a4_qat - ppl_fp16_cont, 2),
            "wall_cont_s": wall_cont,
            "wall_qat_s": wall_qat,
        }
        del m
        torch.cuda.empty_cache()

    # ==================== Save Raw JSON & Generate Clean Publication Plots ====================
    out_json = {
        "env": env_info,
        "verification_gate": gate_res,
        "exp8a_length_isolation": exp8a_res,
        "exp8b_causal_quant": exp8b_res,
    }
    Path("r8_results.json").write_text(json.dumps(out_json, indent=2))

    # Plot 1: Exp 8A 2x2 Length-Extrapolation Isolation (Fixed Target Spans)
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2))
    Ts = ["256", "512", "1024", "2048"]
    Ti = [256, 512, 1024, 2048]
    styles = [
        ("M1. SU(2) + Decay + 3T",       "#d62728", "o", "-"),
        ("M2. SU(2) No-Decay + 3T",      "#ff7f0e", "s", "--"),
        ("M3. Llama + Decay + 3T",       "#2ca02c", "D", "-"),
        ("M4. Llama No-Decay (RoPE)+3T", "#1f77b4", "^", "--"),
    ]
    for name, col, mk, ls in styles:
        vals_t = [exp8a_res[name]["fixed_target_ppl"][t] for t in Ts]
        vals_f = [exp8a_res[name]["full_window_ppl"][t] for t in Ts]
        axes[0].plot(Ti, vals_t, color=col, marker=mk, linestyle=ls, linewidth=2.4, label=name)
        axes[1].plot(Ti, vals_f, color=col, marker=mk, linestyle=ls, linewidth=2.4, label=name)

    for ax, title in [
        (axes[0], "Exp 8A: 2×2 Isolation — Identical 20,480 Target Tokens"),
        (axes[1], "Exp 8A: 2×2 Isolation — Full-Window Perplexity"),
    ]:
        ax.axvline(256, color="gray", linestyle=":", label="Train ctx=256")
        ax.set_yscale("log")
        ax.set_xticks(Ti)
        ax.set_xlabel("Evaluation Context Length T (Zero-Shot)")
        ax.set_ylabel("Validation Perplexity (log scale, lower=better)")
        ax.set_title(title)
        ax.legend(fontsize=8.5)
        ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("r8_length_isolation.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Plot 2: Exp 8B Strictly Causal Per-Token Quantization + Measured Input Outliers
    fig, axes = plt.subplots(1, 2, figsize=(15.2, 5.2))
    q_labels = ["FP16", "W8A8", "W4A8", "W4A4", "W2A4\n(Post)", "FP16\nCont", "W2A4\n(QAT)"]
    x_pos = np.arange(len(q_labels))
    w = 0.26
    m_list = [
        ("M1. SU(2) + Decay + 3T",       "#d62728", -w),
        ("M3. Llama + Decay + 3T",       "#2ca02c",  0.0),
        ("M4. Llama No-Decay (RoPE)+3T", "#1f77b4",  w),
    ]
    for name, col, off in m_list:
        r = exp8b_res[name]
        vals = [r["causal_posthoc_ppl"][k] for k in ("FP16", "W8A8", "W4A8", "W4A4", "W2A4")] + [r["fp16_cont_ppl"], r["causal_w2a4_qat_ppl"]]
        bars = axes[0].bar(x_pos + off, vals, w, color=col, label=name, alpha=0.92)
        for bar, v in zip(bars, vals):
            txt = f"{v:.0f}" if v < 10000 else f"{v/1000:.0f}k"
            axes[0].text(bar.get_x() + bar.get_width() / 2, v * 1.06, txt, ha="center", va="bottom", fontsize=6.8, fontweight="bold")
    axes[0].set_yscale("log")
    axes[0].set_xticks(x_pos); axes[0].set_xticklabels(q_labels, fontsize=8.5)
    axes[0].set_ylabel("WikiText-103 Perplexity (log scale, lower=better)")
    axes[0].set_title("Exp 8B: Strictly Causal Per-Token Block-Linear Fake Quantization")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.3)

    # Right panel: Actual measured max/RMS of all 4 quantized linear inputs!
    tags = ["qkv", "proj", "ffn_in", "ffn_swiglu_mid"]
    t_pos = np.arange(len(tags))
    for name, col, off in m_list:
        vals = [exp8b_res[name]["qlinear_input_max_rms"][t] for t in tags]
        bars = axes[1].bar(t_pos + off, vals, w, color=col, label=name, alpha=0.92)
        for bar, v in zip(bars, vals):
            axes[1].text(bar.get_x() + bar.get_width() / 2, v + 0.15, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    axes[1].set_xticks(t_pos); axes[1].set_xticklabels(["QKV input", "Attn Proj input", "FFN/Field input", "SwiGLU mid\n(silu*x2)"], fontsize=8.5)
    axes[1].set_ylabel("Measured Input max / RMS (mean over 6 layers)")
    axes[1].set_title("Actual Outlier Ratios Entering Each Quantized Linear Layer")
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig("r8_causal_quant.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("ROUND8_ALL_DONE")
