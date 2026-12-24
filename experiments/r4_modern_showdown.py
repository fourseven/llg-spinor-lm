"""Round 4: Make-or-Break Modern Showdown (L4 GPU).
4A: Fair Needle-in-a-Haystack: Modern RoPE+SwiGLU Transformer vs Quartic-Spin-LLG (p=4)
    + Post-Grokking 2-bit + Noisy sLLG fine-tuning.
4B: Real Subword BPE LM (~20.5M params, GPT-2 BPE vocab=50,257, WikiText-103, ctx=256):
    Modern Llama-style (RoPE + SwiGLU + RMSNorm) vs Quartic-LLG+SwiGLU vs Full Spintronic All-LLG (p=4)
    vs 2-bit + Noisy sLLG adapted Full Spintronic.
"""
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

torch.manual_seed(42)
np.random.seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if device.type == "cuda":
    torch.set_float32_matmul_precision("high")
    print(f"Using CUDA GPU: {torch.cuda.get_device_name(0)} ({torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB)")


# ==================== Core Primitives ====================
def cayley_rotate(m: torch.Tensor, omega: torch.Tensor, dt: float) -> torch.Tensor:
    v = 0.5 * dt * omega
    v2 = (v * v).sum(dim=-1, keepdim=True)
    vm = (v * m).sum(dim=-1, keepdim=True)
    vx_m = torch.linalg.cross(v, m, dim=-1)
    return ((1.0 - v2) * m + 2.0 * vm * v + 2.0 * vx_m) / (1.0 + v2)


def llg_step(m, H, gamma, lam, dt=0.5, noise_std=0.0):
    orig = m.dtype
    m = m.float()
    H = H.float()
    gamma = gamma.float() if isinstance(gamma, torch.Tensor) else gamma
    lam = lam.float() if isinstance(lam, torch.Tensor) else lam
    H_eff = H + (noise_std / math.sqrt(dt)) * torch.randn_like(H) if noise_std > 0.0 else H
    w1 = gamma * H_eff + lam * torch.linalg.cross(m, H_eff, dim=-1)
    m_mid = cayley_rotate(m, w1, 0.5 * dt)
    w2 = gamma * H_eff + lam * torch.linalg.cross(m_mid, H_eff, dim=-1)
    return cayley_rotate(m, w2, dt).to(orig)


def ste_quantize(w: torch.Tensor, bits: int) -> torch.Tensor:
    if bits >= 32:
        return w
    if bits == 2:
        amax = w.detach().abs().max().clamp(min=1e-6)
        delta = amax / 1.5
        q = torch.clamp(torch.floor(w / delta) + 0.5, -1.5, 1.5)
        w_q = q * delta
        return w + (w_q - w).detach()
    qmax = (1 << (bits - 1)) - 1
    scale = (w.detach().abs().max() / qmax).clamp(min=1e-6)
    w_q = torch.clamp(torch.round(w / scale), -qmax, qmax) * scale
    return w + (w_q - w).detach()


class QuantLinear(nn.Module):
    def __init__(self, in_f, out_f, bias=False, bits=32):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_f, in_f))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        self.bias = nn.Parameter(torch.zeros(out_f)) if bias else None
        self.bits = bits

    def forward(self, x):
        return F.linear(x, ste_quantize(self.weight, self.bits), self.bias)


def set_model_bits(model: nn.Module, bits: int):
    for mod in model.modules():
        if isinstance(mod, QuantLinear):
            mod.bits = bits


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
        self.w12 = nn.Linear(d_model, 2 * hidden_dim, bias=False)
        self.w3 = nn.Linear(hidden_dim, d_model, bias=False)

    def forward(self, x):
        x1, x2 = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(x1) * x2)


def precompute_rope(seq_len: int, head_dim: int, base: float = 10000.0, device=None):
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    t = torch.arange(seq_len, device=device).float()
    freqs = torch.outer(t, inv_freq)
    return torch.cos(freqs), torch.sin(freqs)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (B, H, T, Dh)
    T = x.size(2)
    c = cos[:T].view(1, 1, T, -1).to(x.dtype)
    s = sin[:T].view(1, 1, T, -1).to(x.dtype)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    out1 = x1 * c - x2 * s
    out2 = x1 * s + x2 * c
    return torch.stack([out1, out2], dim=-1).flatten(-2)


# ==================== Modern Llama-Style Block vs Quartic-Spin-LLG Block ====================
class ModernLlamaBlock(nn.Module):
    """Gold-standard modern Transformer block: RMSNorm + RoPE + Softmax SDPA + SwiGLU."""
    def __init__(self, d_model: int, n_heads: int, swiglu_hidden: int):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = RMSNorm(d_model)
        self.mlp = SwiGLU(d_model, swiglu_hidden)

    def forward(self, x, cos, sin, noise_std=0.0):
        B, T, D = x.shape
        q, k, v = self.qkv(self.norm1(x)).chunk(3, dim=-1)
        q = apply_rope(q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2), cos, sin)
        k = apply_rope(k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2), cos, sin)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(out.transpose(1, 2).contiguous().view(B, T, D))
        x = x + self.mlp(self.norm2(x))
        return x


class QuarticLLGBlock(nn.Module):
    """Quartic-Spin-LLG (p=4, ZERO softmax, 3D spins on S^2, strong underdamped precession).
    intra_mode='swiglu' (hybrid) or 'spin_field' (100% All-LLG, zero MLPs!).
    """
    def __init__(self, d_model: int, n_heads: int, power: int = 4, intra_mode: str = "spin_field", hidden_dim: int = 0, bits: int = 32, dt: float = 0.5):
        super().__init__()
        assert d_model % 3 == 0 and d_model % n_heads == 0
        self.d_model = d_model
        self.n_spins = d_model // 3
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.power = power
        self.intra_mode = intra_mode
        self.dt = dt

        self.qkv = QuantLinear(d_model, 3 * d_model, bias=False, bits=bits)
        self.proj = QuantLinear(d_model, d_model, bias=False, bits=bits)
        # Multi-scale physical magnon decay rates (very long-range to ultra-local)
        self.raw_decay = nn.Parameter(torch.linspace(-5.0, 0.3, n_heads))
        self.H_bias = nn.Parameter(torch.zeros(1, 1, self.n_spins, 3))
        self.raw_lam = nn.Parameter(torch.full((1, 1, self.n_spins, 1), 0.55))
        signs = torch.sign(torch.randn(1, 1, self.n_spins, 1))
        signs[signs == 0] = 1.0
        self.gamma = nn.Parameter(1.2 * signs)

        if intra_mode == "swiglu":
            self.norm2 = RMSNorm(d_model)
            self.mlp = SwiGLU(d_model, hidden_dim)
        elif intra_mode == "spin_field":
            # Param-matched intra-token nonlinear spin field evolved strictly via llg_step
            self.sf_in = QuantLinear(d_model, hidden_dim, bias=True, bits=bits)
            self.sf_out = QuantLinear(hidden_dim, d_model, bias=False, bits=bits)
            self.raw_lam2 = nn.Parameter(torch.full((1, 1, self.n_spins, 1), 0.55))
            signs2 = torch.sign(torch.randn(1, 1, self.n_spins, 1))
            signs2[signs2 == 0] = 1.0
            self.gamma2 = nn.Parameter(1.2 * signs2)
        else:
            raise ValueError(intra_mode)

    def forward(self, x, cos, sin, noise_std=0.0):
        B, T, D = x.shape
        m = F.normalize(x.view(B, T, self.n_spins, 3), dim=-1, eps=1e-6)
        mf = m.view(B, T, D)

        q, k, v = self.qkv(mf).chunk(3, dim=-1)
        q = F.normalize(q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2), dim=-1)
        k = F.normalize(k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2), dim=-1)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        pos = torch.arange(T, device=x.device, dtype=torch.float32)
        dist = (pos[:, None] - pos[None, :]).clamp(min=0)
        causal = torch.tril(torch.ones(T, T, device=x.device, dtype=torch.float32))
        rates = F.softplus(self.raw_decay).view(1, self.n_heads, 1, 1)
        decay = torch.exp(-rates * dist.view(1, 1, T, T)) * causal.view(1, 1, T, T)

        # Quartic (p=4) polynomial spin sharpening — zero exp/softmax!
        sim = 0.5 * (1.0 + torch.matmul(q, k.transpose(-2, -1)))
        scores = (sim ** self.power) * decay.to(q.dtype)
        w = scores / (scores.sum(dim=-1, keepdim=True) + 1e-6)
        H_attn = self.proj(torch.matmul(w, v).transpose(1, 2).contiguous().view(B, T, D))
        H_eff = H_attn.view(B, T, self.n_spins, 3) + self.H_bias

        m = llg_step(m, H_eff, gamma=self.gamma, lam=F.softplus(self.raw_lam), dt=self.dt, noise_std=noise_std)

        if self.intra_mode == "spin_field":
            H_loc = self.sf_out(torch.tanh(self.sf_in(m.view(B, T, D)))).view(B, T, self.n_spins, 3)
            m = llg_step(m, H_loc, gamma=self.gamma2, lam=F.softplus(self.raw_lam2), dt=self.dt, noise_std=noise_std)
            return m.view(B, T, D)
        else:
            out = m.view(B, T, D)
            return out + self.mlp(self.norm2(out))


class ModernShowdownLM(nn.Module):
    def __init__(self, vocab_size, block_size, d_model, n_heads, n_layers, arch="llama", intra_mode="spin_field", bits=32, tie_weights=True):
        super().__init__()
        self.block_size = block_size
        self.arch = arch
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        nn.init.normal_(self.tok_emb.weight, std=0.02)
        # Note: Llama uses RoPE (no pos_emb needed); Quartic-LLG uses magnon decay + small learned pos_emb
        self.use_pos_emb = (arch != "llama")
        if self.use_pos_emb:
            self.pos_emb = nn.Embedding(block_size, d_model)
            nn.init.normal_(self.pos_emb.weight, std=0.02)

        # Match parameter budget between SwiGLU (3*d*h_s) and SpinField (2*d*h_f):
        # SwiGLU hidden = round(8/3 * d) -> 3*d*(8/3 d) = 8 d^2; SpinField hidden = 4*d -> 2*d*(4d) = 8 d^2!
        swiglu_h = int(round((8.0 / 3.0) * d_model / 16) * 16)
        sf_h = 4 * d_model

        if arch == "llama":
            self.blocks = nn.ModuleList([ModernLlamaBlock(d_model, n_heads, swiglu_h) for _ in range(n_layers)])
        else:
            h_dim = swiglu_h if intra_mode == "swiglu" else sf_h
            self.blocks = nn.ModuleList([
                QuarticLLGBlock(d_model, n_heads, power=4, intra_mode=intra_mode, hidden_dim=h_dim, bits=bits)
                for _ in range(n_layers)
            ])

        self.norm_f = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        if tie_weights:
            self.lm_head.weight = self.tok_emb.weight

        cos, sin = precompute_rope(block_size, d_model // n_heads)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def forward(self, idx, targets=None, mask=None, noise_std=0.0):
        B, T = idx.shape
        x = self.tok_emb(idx)
        if self.use_pos_emb:
            x = x + self.pos_emb(torch.arange(T, device=idx.device))
        for blk in self.blocks:
            x = blk(x, self.rope_cos, self.rope_sin, noise_std=noise_std)
        logits = self.lm_head(self.norm_f(x))
        loss = None
        if targets is not None:
            if mask is not None:
                loss = F.cross_entropy(logits[mask], targets[mask])
            else:
                loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss


def count_params(m):
    return sum(p.numel() for p in m.parameters())


# ==================== PART 4A: Fair RoPE vs Quartic-LLG Needle-in-a-Haystack ====================
print("\n" + "=" * 70)
print("PART 4A: Fair RoPE+SwiGLU vs Quartic-Spin-LLG (p=4) + Post-Grokking 2-bit QAT")
print("=" * 70)

N_K, N_V, N_P, N_Q = 24, 24, 16, 8
SEP = N_K + N_V
AR_VOCAB = SEP + 1
AR_SL = 2 * N_P + 1 + 2 * N_Q  # 49


def sample_ar_batch(B=256):
    keys = torch.stack([torch.randperm(N_K)[:N_P] for _ in range(B)])
    vals = torch.stack([torch.randperm(N_V)[:N_P] + N_K for _ in range(B)])
    pairs = torch.stack([keys, vals], dim=-1).view(B, 2 * N_P)
    qi = torch.stack([torch.randperm(N_P)[:N_Q] for _ in range(B)])
    q = torch.stack([torch.gather(keys, 1, qi), torch.gather(vals, 1, qi)], dim=-1).view(B, 2 * N_Q)
    seq = torch.cat([pairs, torch.full((B, 1), SEP), q], dim=1)
    x, y = seq[:, :-1].to(device), seq[:, 1:].to(device)
    qpos = [2 * N_P + 1 + 2 * r for r in range(N_Q)]
    mask = torch.zeros_like(y, dtype=torch.bool)
    for p in qpos:
        mask[:, p] = True
    dists = (torch.tensor(qpos).unsqueeze(0) - (2 * qi + 1)).to(device)
    return x, y, mask, dists, qpos


@torch.no_grad()
def eval_ar(model, n_batches=30, noise_std=0.0):
    model.eval()
    c_all, t_all = 0, 0
    buckets = {"Near (1-16)": [0, 0], "Mid (17-32)": [0, 0], "Far (33-48)": [0, 0]}
    for _ in range(n_batches):
        x, y, _, dists, qpos = sample_ar_batch(256)
        logits, _ = model(x, noise_std=noise_std)
        hit = logits[:, qpos].argmax(-1) == y[:, qpos]
        c_all += hit.sum().item()
        t_all += hit.numel()
        for nm, (lo, hi) in [("Near (1-16)", (1, 16)), ("Mid (17-32)", (17, 32)), ("Far (33-48)", (33, 48))]:
            bm = (dists >= lo) & (dists <= hi)
            buckets[nm][0] += hit[bm].sum().item()
            buckets[nm][1] += bm.sum().item()
    model.train()
    return {"overall": 100.0 * c_all / t_all, **{k: 100.0 * v[0] / max(v[1], 1) for k, v in buckets.items()}}


def train_ar(model, name, steps=1200, lr=2e-3, train_noise=0.0):
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and amp_dtype == torch.float16))
    hist = {"step": [], "acc": []}
    t0 = time.time()
    print(f"--- AR {name} ({count_params(model)/1e6:.2f}M params) ---")
    for s in range(steps + 1):
        if s % 200 == 0 or s == steps:
            r = eval_ar(model, n_batches=15, noise_std=train_noise)
            hist["step"].append(s)
            hist["acc"].append(r["overall"])
            print(f"  step {s:4d}/{steps} | overall {r['overall']:5.1f}% | Near {r['Near (1-16)']:5.1f}% | Mid {r['Mid (17-32)']:5.1f}% | Far {r['Far (33-48)']:5.1f}% | {time.time()-t0:.1f}s")
            if s == steps:
                break
        x, y, mask, _, _ = sample_ar_batch(256)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
            _, loss = model(x, y, mask=mask, noise_std=train_noise)
        if scaler.is_enabled():
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
    return model, hist


torch.manual_seed(42)
m_ar_llama = ModernShowdownLM(AR_VOCAB, AR_SL, d_model=192, n_heads=4, n_layers=2, arch="llama", tie_weights=False)
m_ar_llama, h_ar_llama = train_ar(m_ar_llama, "Modern Llama (RoPE+SwiGLU)", steps=1200, lr=2e-3)
res_ar_llama = eval_ar(m_ar_llama, n_batches=30, noise_std=0.0)

torch.manual_seed(42)
m_ar_llg = ModernShowdownLM(AR_VOCAB, AR_SL, d_model=192, n_heads=4, n_layers=2, arch="llg", intra_mode="spin_field", tie_weights=False)
m_ar_llg, h_ar_llg = train_ar(m_ar_llg, "Quartic-Spin-LLG (p=4, All-LLG, FP32)", steps=1200, lr=2e-3)
res_ar_llg_clean = eval_ar(m_ar_llg, n_batches=30, noise_std=0.0)
res_ar_llg_noisy = eval_ar(m_ar_llg, n_batches=30, noise_std=0.20)

# Post-Grokking 2-bit + Noisy sLLG Fine-Tune!
import copy
m_ar_qat = copy.deepcopy(m_ar_llg)
set_model_bits(m_ar_qat, 2)
res_posthoc_2b = eval_ar(m_ar_qat, n_batches=20, noise_std=0.20)
print(f"  [Before QAT fine-tune] Post-hoc 2-bit + σ=0.20 noise: {res_posthoc_2b['overall']:.1f}%")
m_ar_qat, h_ar_qat = train_ar(m_ar_qat, "Quartic-Spin-LLG -> Post-Grok 2-bit+Noisy QAT", steps=400, lr=5e-4, train_noise=0.20)
res_ar_qat_clean = eval_ar(m_ar_qat, n_batches=30, noise_std=0.0)
res_ar_qat_noisy = eval_ar(m_ar_qat, n_batches=30, noise_std=0.20)
print(f"FINAL 4A | Llama={res_ar_llama['overall']:.1f}% | Quartic-LLG={res_ar_llg_clean['overall']:.1f}% (noisy={res_ar_llg_noisy['overall']:.1f}%) | Post-Grok 2b+Noisy={res_ar_qat_clean['overall']:.1f}% (noisy={res_ar_qat_noisy['overall']:.1f}%, Far={res_ar_qat_noisy['Far (33-48)']:.1f}%)")

fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.8))
axes[0].plot(h_ar_llama["step"], h_ar_llama["acc"], marker="o", label="Modern Llama (RoPE + SwiGLU + Softmax)")
axes[0].plot(h_ar_llg["step"], h_ar_llg["acc"], marker="s", label="Quartic-Spin-LLG (p=4, ZERO Softmax/MLP)")
axes[0].plot([1200 + s for s in h_ar_qat["step"]], h_ar_qat["acc"], marker="^", linestyle="--", label="Post-Grok 2-bit + σ=0.20 sLLG Fine-Tune")
axes[0].axvline(1200, color="gray", linestyle=":", alpha=0.6)
axes[0].set_title("Exp 4A-1: Fair RoPE+SwiGLU vs Quartic-LLG + Post-Grok 2-bit QAT")
axes[0].set_xlabel("Training step")
axes[0].set_ylabel("Exact-match recall accuracy (%)")
axes[0].set_ylim(-2, 105)
axes[0].legend(fontsize=8.5)
axes[0].grid(alpha=0.3)

bar_labels = ["Llama\n(RoPE+SwiGLU)", "Quartic-LLG\nFP32 (clean)", "Quartic-LLG\nFP32 (σ=0.2)", "Post-hoc 2b\n(no QAT)", "Post-Grok 2b\nQAT (clean)", "Post-Grok 2b\nQAT (σ=0.2)"]
bar_vals = [res_ar_llama["overall"], res_ar_llg_clean["overall"], res_ar_llg_noisy["overall"], res_posthoc_2b["overall"], res_ar_qat_clean["overall"], res_ar_qat_noisy["overall"]]
bar_far = [res_ar_llama["Far (33-48)"], res_ar_llg_clean["Far (33-48)"], res_ar_llg_noisy["Far (33-48)"], res_posthoc_2b["Far (33-48)"], res_ar_qat_clean["Far (33-48)"], res_ar_qat_noisy["Far (33-48)"]]
xp = np.arange(len(bar_labels))
w = 0.35
axes[1].bar(xp - w/2, bar_vals, width=w, label="Overall")
axes[1].bar(xp + w/2, bar_far, width=w, label="Far (33-48 tok)")
axes[1].set_xticks(xp)
axes[1].set_xticklabels(bar_labels, fontsize=8)
axes[1].set_ylim(0, 112)
axes[1].set_title("Exp 4A-2: Final Recall Accuracy (Overall & Far Distance)")
axes[1].set_ylabel("Accuracy (%)")
axes[1].legend()
axes[1].grid(axis="y", alpha=0.3)
for i, v in enumerate(bar_vals):
    axes[1].text(i - w/2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.5)
plt.tight_layout()
plt.savefig("r4a_rope_recall.png", dpi=150, bbox_inches="tight")
plt.close()


# ==================== PART 4B: Real Subword BPE LM Showdown (~20.5M params) ====================
print("\n" + "=" * 70)
print("PART 4B: Real BPE WikiText-103 Showdown (~20.5M params, ctx=256, L4 GPU)")
print("=" * 70)

enc = tiktoken.get_encoding("gpt2")
BPE_VOCAB = enc.n_vocab  # 50,257

print("Loading WikiText-103 via Hugging Face datasets...")
ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1")


def tokenize_split(split_texts, max_tokens=None):
    chunks = []
    total = 0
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


t_tok = time.time()
# 15M train BPE tokens (more than enough for 1500 steps * 8192 = 12.3M unique tokens -> 1-epoch streaming!)
train_bpe = tokenize_split(ds["train"]["text"], max_tokens=15_000_000)
val_bpe = tokenize_split(ds["validation"]["text"], max_tokens=None)
print(f"Tokenized in {time.time()-t_tok:.1f}s | train={len(train_bpe):,} BPE tokens | val={len(val_bpe):,} BPE tokens | vocab={BPE_VOCAB}")

BLOCK = 256
BS = 32
STEPS_BPE = 1500
D_MODEL = 288   # 96 unit 3D spins, head_dim=48, tied emb=14.5M + 6L body ~6M = ~20.5M params!
N_HEADS = 6
N_LAYERS = 6


def get_bpe_batch(split):
    src = train_bpe if split == "train" else val_bpe
    ix = torch.randint(len(src) - BLOCK - 1, (BS,))
    x = torch.stack([src[i : i + BLOCK] for i in ix]).long().to(device)
    y = torch.stack([src[i + 1 : i + BLOCK + 1] for i in ix]).long().to(device)
    return x, y


@torch.no_grad()
def eval_bpe(model, n_batches=30, noise_std=0.0):
    model.eval()
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    losses = []
    for _ in range(n_batches):
        x, y = get_bpe_batch("val")
        with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
            _, loss = model(x, y, noise_std=noise_std)
        losses.append(loss.item())
    model.train()
    return float(np.mean(losses))


def train_bpe_model(model, name, steps=STEPS_BPE, lr=6e-4, qat_from_step=None, qat_noise=0.20):
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.1)
    warmup = 100
    def lr_fn(s):
        if s < warmup:
            return (s + 1) / warmup
        prog = (s - warmup) / max(steps - warmup, 1)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and amp_dtype == torch.float16))

    hist = {"step": [], "val_loss": [], "val_ppl": []}
    t0 = time.time()
    print(f"=== BPE Training {name} ({count_params(model)/1e6:.2f}M params) ===")
    qat_active = False
    for step in range(steps + 1):
        if qat_from_step is not None and step == qat_from_step and not qat_active:
            print(f"  [step {step}] Switching to 2-bit STE QAT + σ={qat_noise} thermal sLLG noise!")
            set_model_bits(model, 2)
            qat_active = True

        if step % 250 == 0 or step == steps:
            vl = eval_bpe(model, n_batches=25, noise_std=(qat_noise if qat_active else 0.0))
            hist["step"].append(step)
            hist["val_loss"].append(vl)
            hist["val_ppl"].append(math.exp(min(vl, 20.0)))
            elapsed = time.time() - t0
            tok_s = (step * BS * BLOCK) / max(elapsed, 1e-3)
            print(f"  step {step:4d}/{steps} | val loss {vl:.3f} (ppl {math.exp(min(vl,20)):6.1f}) | {elapsed:5.1f}s ({tok_s/1e3:5.1f}k tok/s)")
            if step == steps:
                break

        x, y = get_bpe_batch("train")
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
            _, loss = model(x, y, noise_std=(qat_noise if qat_active else 0.0))
        if scaler.is_enabled():
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

    wall = time.time() - t0
    tok_s = (steps * BS * BLOCK) / wall
    return model, hist, wall, tok_s


bpe_configs = [
    ("1. Modern Llama (RoPE+SwiGLU+RMSNorm)", dict(arch="llama"), None),
    ("2. Quartic-LLG (p=4) + SwiGLU (No Softmax)", dict(arch="llg", intra_mode="swiglu"), None),
    ("3. Full Spintronic Quartic-LLG (p=4, All-LLG, No MLP)", dict(arch="llg", intra_mode="spin_field"), None),
    ("4. Full Spintronic -> 2-bit+Noisy sLLG (QAT@1200)", dict(arch="llg", intra_mode="spin_field"), 1200),
]

bpe_models = {}
bpe_hists = {}
bpe_summary = {}

for name, cfg, qat_step in bpe_configs:
    torch.manual_seed(42)
    m = ModernShowdownLM(BPE_VOCAB, BLOCK, D_MODEL, N_HEADS, N_LAYERS, **cfg)
    m, h, wall, tok_s = train_bpe_model(m, name, steps=STEPS_BPE, lr=6e-4, qat_from_step=qat_step, qat_noise=0.20)
    bpe_models[name] = m
    bpe_hists[name] = h
    vl_clean = eval_bpe(m, n_batches=40, noise_std=0.0)
    vl_noisy = eval_bpe(m, n_batches=40, noise_std=0.25) if cfg["arch"] == "llg" else None
    bpe_summary[name] = {
        "params_M": round(count_params(m) / 1e6, 2),
        "val_loss_clean": round(vl_clean, 4),
        "val_ppl_clean": round(math.exp(vl_clean), 2),
        "val_loss_noisy025": round(vl_noisy, 4) if vl_noisy is not None else None,
        "val_ppl_noisy025": round(math.exp(vl_noisy), 2) if vl_noisy is not None else None,
        "wall_s": round(wall, 1),
        "k_tok_per_s": round(tok_s / 1e3, 1),
    }
    print(f"FINAL BPE {name}: {bpe_summary[name]}")


# Sample generation from Modern Llama vs Full Spintronic (p=4)
@torch.no_grad()
def gen_bpe(model, prompt="The Landau-Lifshitz-Gilbert equation describes", max_new=60, temp=0.8, noise_std=0.0):
    model.eval()
    ids = torch.tensor([enc.encode_ordinary(prompt)], dtype=torch.long, device=device)
    for _ in range(max_new):
        logits, _ = model(ids[:, -BLOCK:], noise_std=noise_std)
        probs = F.softmax(logits[:, -1, :].float() / temp, dim=-1)
        nxt = torch.multinomial(probs, 1)
        ids = torch.cat([ids, nxt], dim=1)
    return enc.decode(ids[0].tolist())


print("\n--- BPE Sample: Modern Llama (RoPE+SwiGLU) ---")
print(gen_bpe(bpe_models["1. Modern Llama (RoPE+SwiGLU+RMSNorm)"]))
print("\n--- BPE Sample: Full Spintronic Quartic-LLG (p=4, All-LLG, FP32) ---")
print(gen_bpe(bpe_models["3. Full Spintronic Quartic-LLG (p=4, All-LLG, No MLP)"]))
print("\n--- BPE Sample: Full Spintronic 2-bit + σ=0.20 Noise ---")
print(gen_bpe(bpe_models["4. Full Spintronic -> 2-bit+Noisy sLLG (QAT@1200)"], noise_std=0.20))

# Plot 4B
fig, axes = plt.subplots(1, 2, figsize=(15, 5.2))
for name, h in bpe_hists.items():
    axes[0].plot(h["step"][1:], h["val_ppl"][1:], marker="o", label=name)
axes[0].set_title("Exp 4B-1: WikiText-103 BPE Perplexity (~20.5M params, ctx=256, 12.3M tok)")
axes[0].set_xlabel("Training step")
axes[0].set_ylabel("Validation Perplexity (lower is better)")
axes[0].legend(fontsize=8.5)
axes[0].grid(alpha=0.3)

short = ["Modern Llama\n(RoPE+SwiGLU)", "Quartic-LLG\n+SwiGLU", "Full Spintronic\nAll-LLG FP32", "Full Spintronic\n2-bit+sLLG"]
xp = np.arange(len(short))
w = 0.34
p_clean = [bpe_summary[n]["val_ppl_clean"] for n, _, _ in bpe_configs]
p_noisy = [bpe_summary[n]["val_ppl_noisy025"] for n, _, _ in bpe_configs]
axes[1].bar(xp - w/2, p_clean, width=w, label="Clean (σ=0.0)")
axes[1].bar(xp[1:] + w/2, p_noisy[1:], width=w, label="Thermal noise (σ=0.25, sLLG)")
axes[1].set_xticks(xp)
axes[1].set_xticklabels(short, fontsize=8.5)
axes[1].set_title("Exp 4B-2: Final WikiText-103 BPE Perplexity (Clean vs. Noisy)")
axes[1].set_ylabel("Validation Perplexity (lower is better)")
axes[1].legend()
axes[1].grid(axis="y", alpha=0.3)
for i, (pc, pn) in enumerate(zip(p_clean, p_noisy)):
    axes[1].text(i - w/2, pc + 1.0, f"{pc:.1f}", ha="center", va="bottom", fontsize=8.5)
    if pn is not None:
        axes[1].text(i + w/2, pn + 1.0, f"{pn:.1f}", ha="center", va="bottom", fontsize=8.5)

plt.tight_layout()
plt.savefig("r4b_bpe_showdown.png", dpi=150, bbox_inches="tight")
plt.close()

Path("r4_results.json").write_text(json.dumps({
    "4a": {
        "llama": res_ar_llama,
        "quartic_llg_clean": res_ar_llg_clean,
        "quartic_llg_noisy": res_ar_llg_noisy,
        "posthoc_2b_noisy": res_posthoc_2b,
        "postgrok_2b_clean": res_ar_qat_clean,
        "postgrok_2b_noisy": res_ar_qat_noisy,
    },
    "4b": bpe_summary,
}, indent=2))
print("DONE_R4")
