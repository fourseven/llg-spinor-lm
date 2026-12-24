"""Round 2A: True Spintronic Coupling (Kill Softmax!) + Noise-Aware sLLG & Low-Bit QAT."""
import math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from r2_common import (
    MLP, QuantLinear, count_params, estimate_loss, get_device,
    llg_step, load_tinyshakespeare, train_model,
)

torch.manual_seed(42)
np.random.seed(42)
device = get_device()
train_data, val_data, vocab_size, stoi, itos = load_tinyshakespeare()


class SpintronicFieldCoupling(nn.Module):
    """Generates effective magnetic field H_eff using 3 levels of physical realism:
    - 'softmax': standard softmax(QK^T) attention field
    - 'bilinear_decay': NO softmax! Pure bilinear spin-spin dot-product * exponential decay
    - 'local_exchange': NO data-dependent QK^T routing at all! Pure exponentially-decaying
      causal Heisenberg/magnon exchange (physical spin chain with learned decay lengths)
    """
    def __init__(self, d_model: int, n_heads: int, coupling: str = "softmax", bits: int = 32):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.coupling = coupling

        if coupling in ("softmax", "bilinear_decay"):
            self.qkv = QuantLinear(d_model, 3 * d_model, bias=False, bits=bits)
        else:
            self.v_proj = QuantLinear(d_model, d_model, bias=False, bits=bits)
        self.proj = QuantLinear(d_model, d_model, bias=False, bits=bits)

        if coupling in ("bilinear_decay", "local_exchange"):
            # Learned per-head spatial/temporal decay rates (multi-scale magnon decay lengths)
            init_rates = torch.linspace(-2.5, 0.5, n_heads)  # softplus -> ~0.08 to ~1.0
            self.raw_decay = nn.Parameter(init_rates)

    def forward(self, x: torch.Tensor, override_bits=None):
        B, T, D = x.shape
        if self.coupling == "softmax":
            q, k, v = self.qkv(x, override_bits=override_bits).chunk(3, dim=-1)
            q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
            k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
            v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            out = out.transpose(1, 2).contiguous().view(B, T, D)
            return self.proj(out, override_bits=override_bits)

        # Build causal exponential distance decay matrix: exp(-rate_h * (i - j)) for j <= i
        pos = torch.arange(T, device=x.device, dtype=torch.float32)
        dist = (pos[:, None] - pos[None, :]).clamp(min=0)  # (T, T)
        causal = torch.tril(torch.ones(T, T, device=x.device, dtype=torch.float32))
        rates = F.softplus(self.raw_decay).view(1, self.n_heads, 1, 1)  # (1, H, 1, 1)
        decay = torch.exp(-rates * dist.view(1, 1, T, T)) * causal.view(1, 1, T, T)

        if self.coupling == "local_exchange":
            # Normalize by causal decay sum (like a leaky physical magnon integrator)
            w = decay / (decay.sum(dim=-1, keepdim=True) + 1e-6)
            v = self.v_proj(x, override_bits=override_bits).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
            out = torch.matmul(w.to(v.dtype), v)
            out = out.transpose(1, 2).contiguous().view(B, T, D)
            return self.proj(out, override_bits=override_bits)

        # bilinear_decay: NO softmax, pure normalized bilinear spin-spin dot product + decay
        q, k, v = self.qkv(x, override_bits=override_bits).chunk(3, dim=-1)
        q = F.normalize(q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2), dim=-1)
        k = F.normalize(k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2), dim=-1)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        # Positive-shifted cosine similarity (1 + q.k) * decay (no exp/softmax!)
        scores = (1.0 + torch.matmul(q, k.transpose(-2, -1))) * decay.to(q.dtype)
        w = scores / (scores.sum(dim=-1, keepdim=True) + 1e-6)
        out = torch.matmul(w, v).transpose(1, 2).contiguous().view(B, T, D)
        return self.proj(out, override_bits=override_bits)


class SpintronicLLGBlock(nn.Module):
    def __init__(self, d_model, n_heads, coupling="softmax", bits=32, use_mlp=True, dt=0.5):
        super().__init__()
        self.n_spins = d_model // 3
        self.dt = dt
        self.field = SpintronicFieldCoupling(d_model, n_heads, coupling=coupling, bits=bits)
        self.H_bias = nn.Parameter(torch.zeros(1, 1, self.n_spins, 3))
        self.raw_lam = nn.Parameter(torch.full((1, 1, self.n_spins, 1), 0.55))
        self.gamma = nn.Parameter(0.3 * torch.randn(1, 1, self.n_spins, 1))
        self.use_mlp = use_mlp
        if use_mlp:
            self.ln2 = nn.LayerNorm(d_model)
            self.mlp = MLP(d_model)

    def forward(self, x, noise_std=0.0, override_bits=None):
        B, T, D = x.shape
        m = F.normalize(x.view(B, T, self.n_spins, 3), dim=-1, eps=1e-6)
        H_eff = self.field(m.view(B, T, D), override_bits=override_bits).view(B, T, self.n_spins, 3) + self.H_bias
        m_next = llg_step(m, H_eff, gamma=self.gamma, lam=F.softplus(self.raw_lam), dt=self.dt, noise_std=noise_std)
        out = m_next.view(B, T, D)
        if self.use_mlp:
            out = out + self.mlp(self.ln2(out))
        return out


class SpintronicLM(nn.Module):
    def __init__(self, vocab_size, block_size=128, d_model=192, n_heads=4, n_layers=6, coupling="softmax", bits=32):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(block_size, d_model)
        self.blocks = nn.ModuleList([
            SpintronicLLGBlock(d_model, n_heads, coupling=coupling, bits=bits) for _ in range(n_layers)
        ])
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, idx, targets=None, noise_std=0.0, override_bits=None):
        B, T = idx.shape
        x = self.tok_emb(idx) + self.pos_emb(torch.arange(T, device=idx.device))
        for blk in self.blocks:
            x = blk(x, noise_std=noise_std, override_bits=override_bits)
        logits = self.lm_head(self.ln_f(x))
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1)) if targets is not None else None
        return logits, loss


ITERS = 600
# Part 1: Kill Softmax — compare coupling physics (all FP32, clean)
coupling_models = {}
coupling_hists = {}
for label, coupling in [
    ("1. Softmax-LLG (standard)", "softmax"),
    ("2. Bilinear-Decay-LLG (No Softmax)", "bilinear_decay"),
    ("3. Local-Exchange-LLG (No QK Routing)", "local_exchange"),
]:
    torch.manual_seed(42)
    m = SpintronicLM(vocab_size, coupling=coupling, bits=32)
    m, h = train_model(m, label, train_data, val_data, device, max_iters=ITERS)
    coupling_models[label] = m
    coupling_hists[label] = h

# Part 2: Noise-Aware sLLG + Low-Bit QAT Co-Design (using Softmax-LLG & Bilinear-LLG)
qat_models = {}
for label, cfg in [
    ("Clean-Trained FP32 LLG", dict(coupling="softmax", bits=32, train_noise=0.0)),
    ("Noise+2bit QAT Softmax-LLG", dict(coupling="softmax", bits=2, train_noise=0.25)),
    ("Noise+1bit QAT Softmax-LLG", dict(coupling="softmax", bits=1, train_noise=0.25)),
    ("Noise+2bit QAT Bilinear-LLG (No Softmax)", dict(coupling="bilinear_decay", bits=2, train_noise=0.25)),
]:
    if label == "Clean-Trained FP32 LLG":
        qat_models[label] = coupling_models["1. Softmax-LLG (standard)"]
        continue
    torch.manual_seed(42)
    m = SpintronicLM(vocab_size, coupling=cfg["coupling"], bits=cfg["bits"])
    m, _ = train_model(
        m, label, train_data, val_data, device, max_iters=ITERS,
        train_noise_std=cfg["train_noise"], eval_noise_std=cfg["train_noise"],
    )
    qat_models[label] = m

# Sweep thermal noise sigma at inference for all QAT models vs clean-trained (at FP32 and 2-bit post-hoc)
noise_stds = [0.0, 0.05, 0.1, 0.25, 0.5, 0.75, 1.0]
sweep = {}
for label, m in qat_models.items():
    vals = [estimate_loss(m, train_data, val_data, device, eval_iters=20, noise_std=s)["val"] for s in noise_stds]
    sweep[label] = vals
    print(f"SWEEP {label}: {[round(v, 3) for v in vals]}")

# Also show post-hoc 2-bit on Clean-Trained for direct comparison
clean_2bit = [
    estimate_loss(qat_models["Clean-Trained FP32 LLG"], train_data, val_data, device, eval_iters=20, noise_std=s, override_bits=2)["val"]
    for s in noise_stds
]
sweep["Clean-Trained -> Post-hoc 2-bit"] = clean_2bit
print(f"SWEEP Clean-Trained -> Post-hoc 2-bit: {[round(v, 3) for v in clean_2bit]}")

# Plot Round 2A
fig, axes = plt.subplots(1, 2, figsize=(14, 5.0))
for label, h in coupling_hists.items():
    axes[0].plot(h["step"], h["val_loss"], marker="o", label=label)
axes[0].set_title("Exp 2A-1: Killing Softmax & All-to-All Routing in LLG")
axes[0].set_xlabel("Training step")
axes[0].set_ylabel("Validation loss")
axes[0].legend(fontsize=9)
axes[0].grid(alpha=0.3)

for label, vals in sweep.items():
    ls = "--" if "Post-hoc" in label else "-"
    axes[1].plot(noise_stds, [math.exp(v) for v in vals], marker="o", linestyle=ls, label=label)
axes[1].set_title("Exp 2A-2: Noise-Aware sLLG + 1/2-Bit QAT Hardware Co-Design")
axes[1].set_xlabel("Inference thermal Langevin noise σ")
axes[1].set_ylabel("Validation Perplexity (log scale)")
axes[1].set_yscale("log")
axes[1].legend(fontsize=8.5)
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig("r2a_spintronic.png", dpi=150, bbox_inches="tight")
plt.close()
print("DONE_R2A")
