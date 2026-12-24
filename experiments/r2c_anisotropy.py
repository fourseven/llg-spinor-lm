"""Round 2C: Replacing MLPs with Physical Nonlinear Magnetic Anisotropy & Intra-Token Spin Exchange."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from r2_common import (
    MLP, count_params, get_device, llg_step, load_tinyshakespeare, train_model,
)

torch.manual_seed(42)
np.random.seed(42)
device = get_device()
train_data, val_data, vocab_size, stoi, itos = load_tinyshakespeare()


class CrystalAnisotropyField(nn.Module):
    """Per-spin uniaxial + cubic crystal anisotropy (exact derivative of E_anis):
       E = -K1 (m.u1)^2 - K2 (m.u2)^4
       H_anis = -dE/dm = 2 K1 (m.u1) u1 + 4 K2 (m.u2)^3 u2
    Plus a local 3x3 single-ion anisotropy tensor M m.
    100% physical per-spin field!
    """
    def __init__(self, n_spins: int):
        super().__init__()
        self.u1 = nn.Parameter(torch.randn(1, 1, n_spins, 3))
        self.u2 = nn.Parameter(torch.randn(1, 1, n_spins, 3))
        self.k1 = nn.Parameter(0.2 * torch.randn(1, 1, n_spins, 1))
        self.k2 = nn.Parameter(0.2 * torch.randn(1, 1, n_spins, 1))
        self.J_self = nn.Parameter(0.1 * torch.randn(n_spins, 3, 3))

    def forward(self, m: torch.Tensor) -> torch.Tensor:
        # m: (B, T, S, 3)
        u1 = F.normalize(self.u1, dim=-1)
        u2 = F.normalize(self.u2, dim=-1)
        p1 = (m * u1).sum(dim=-1, keepdim=True)
        p2 = (m * u2).sum(dim=-1, keepdim=True)
        H_uni = 2.0 * self.k1 * p1 * u1
        H_cub = 4.0 * self.k2 * (p2 ** 3) * u2
        H_lin = torch.einsum("btsi,sij->btsj", m, self.J_self)
        return H_uni + H_cub + H_lin


class MultiSpinAnisotropyExchangeField(nn.Module):
    """Physical intra-token multi-spin quartic anisotropy / biquadratic exchange:
       E_local(m_1..m_S) = -sum_k (1/4) (u_k . m_flat)^4 - (1/2) m_flat^T J m_flat
       Wait: a smooth bounded physical spin potential E = -sum_k c_k * log(cosh(u_k . m_flat))
       gives exact conservative field H_local = -dE/dm = sum_k c_k * tanh(u_k . m_flat) * u_k
       (plus asymmetric Dzyaloshinskii-Moriya / exchange readout W_out tanh(W_in m_flat))!
       Every spin update STILL happens strictly through llg_step on (S^2)^S — zero residual MLP!
    """
    def __init__(self, d_model: int, hidden_mult: int = 4, conservative: bool = False):
        super().__init__()
        self.d_model = d_model
        self.n_spins = d_model // 3
        self.conservative = conservative
        h = hidden_mult * d_model
        self.W_in = nn.Linear(d_model, h, bias=True)
        if conservative:
            # Strict gradient of scalar spin energy E(m) = -sum_k a_k log cosh(W_in m + b)
            # => H_local = -dE/dm = W_in^T (a * tanh(W_in m + b))
            self.alpha = nn.Parameter(torch.full((h,), 0.05))
        else:
            # General non-conservative spin-torque / exchange field H_local(m)
            self.W_out = nn.Linear(h, d_model, bias=False)
            nn.init.normal_(self.W_out.weight, std=0.02)

    def forward(self, m: torch.Tensor) -> torch.Tensor:
        B, T, S, _ = m.shape
        mf = m.view(B, T, self.d_model)
        act = torch.tanh(self.W_in(mf))
        if self.conservative:
            H_flat = F.linear(act * self.alpha, self.W_in.weight.t())
        else:
            H_flat = self.W_out(act)
        return H_flat.view(B, T, S, 3)


class AnisotropyLLGBlock(nn.Module):
    def __init__(self, d_model, n_heads, variant="mlp", dt=0.5):
        super().__init__()
        self.n_spins = d_model // 3
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.dt = dt
        self.variant = variant

        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.H_bias = nn.Parameter(torch.zeros(1, 1, self.n_spins, 3))
        self.raw_lam = nn.Parameter(torch.full((1, 1, self.n_spins, 1), 0.55))
        self.gamma = nn.Parameter(0.3 * torch.randn(1, 1, self.n_spins, 1))

        if variant == "mlp":
            self.ln2 = nn.LayerNorm(d_model)
            self.mlp = MLP(d_model)
        elif variant == "crystal":
            self.anis = CrystalAnisotropyField(self.n_spins)
        elif variant == "conservative_spin":
            # Energy-conserving gradient field -dE/dm inside a second LLG step
            self.anis = MultiSpinAnisotropyExchangeField(d_model, hidden_mult=4, conservative=True)
            self.raw_lam2 = nn.Parameter(torch.full((1, 1, self.n_spins, 1), 0.55))
            self.gamma2 = nn.Parameter(0.3 * torch.randn(1, 1, self.n_spins, 1))
        elif variant == "general_spin_field":
            # General nonlinear intra-token magnetic field inside a second LLG step (param-matched to MLP)
            self.anis = MultiSpinAnisotropyExchangeField(d_model, hidden_mult=4, conservative=False)
            self.raw_lam2 = nn.Parameter(torch.full((1, 1, self.n_spins, 1), 0.55))
            self.gamma2 = nn.Parameter(0.3 * torch.randn(1, 1, self.n_spins, 1))
        elif variant == "none":
            pass
        else:
            raise ValueError(variant)

    def forward(self, x, noise_std=0.0):
        B, T, D = x.shape
        m = F.normalize(x.view(B, T, self.n_spins, 3), dim=-1, eps=1e-6)
        mf = m.view(B, T, D)
        q, k, v = self.qkv(mf).chunk(3, dim=-1)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        H_eff = self.proj(attn.transpose(1, 2).contiguous().view(B, T, D)).view(B, T, self.n_spins, 3) + self.H_bias

        if self.variant == "crystal":
            H_eff = H_eff + self.anis(m)

        m = llg_step(m, H_eff, gamma=self.gamma, lam=F.softplus(self.raw_lam), dt=self.dt, noise_std=noise_std)

        if self.variant in ("conservative_spin", "general_spin_field"):
            # Second purely spherical LLG evolution driven by intra-token nonlinear spin energy/field!
            H_loc = self.anis(m)
            m = llg_step(m, H_loc, gamma=self.gamma2, lam=F.softplus(self.raw_lam2), dt=self.dt, noise_std=noise_std)

        out = m.view(B, T, D)
        if self.variant == "mlp":
            out = out + self.mlp(self.ln2(out))
        return out


class AnisotropyLM(nn.Module):
    def __init__(self, vocab_size, block_size=128, d_model=192, n_heads=4, n_layers=6, variant="mlp"):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(block_size, d_model)
        self.blocks = nn.ModuleList([
            AnisotropyLLGBlock(d_model, n_heads, variant=variant) for _ in range(n_layers)
        ])
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, idx, targets=None, noise_std=0.0):
        B, T = idx.shape
        x = self.tok_emb(idx) + self.pos_emb(torch.arange(T, device=idx.device))
        for blk in self.blocks:
            x = blk(x, noise_std=noise_std)
        logits = self.lm_head(self.ln_f(x))
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1)) if targets is not None else None
        return logits, loss


ITERS = 600
hists = {}
final_vals = {}
param_counts = {}
for label, variant in [
    ("1. LLG + Standard MLP (ref)", "mlp"),
    ("2. Pure LLG (No MLP, Attn only)", "none"),
    ("3. LLG + Per-Spin Crystal Anisotropy", "crystal"),
    ("4. LLG + Conservative Spin-Energy Field (-dE/dm)", "conservative_spin"),
    ("5. LLG + General Intra-Token Spin Field (All-LLG)", "general_spin_field"),
]:
    torch.manual_seed(42)
    m = AnisotropyLM(vocab_size, variant=variant)
    m, h = train_model(m, label, train_data, val_data, device, max_iters=ITERS)
    hists[label] = h
    final_vals[label] = h["val_loss"][-1]
    param_counts[label] = count_params(m) / 1e6

fig, axes = plt.subplots(1, 2, figsize=(14, 5.0))
for label, h in hists.items():
    axes[0].plot(h["step"], h["val_loss"], marker="o", label=label)
axes[0].set_title("Exp 2C-1: Replacing MLPs with Physical Spin Fields Inside LLG")
axes[0].set_xlabel("Training step")
axes[0].set_ylabel("Validation loss")
axes[0].legend(fontsize=8.5)
axes[0].grid(alpha=0.3)

names_short = [
    "LLG + MLP\n(ref)",
    "Pure LLG\n(No MLP)",
    "Per-Spin\nCrystal Anis",
    "Conservative\n-dE/dm Field",
    "All-LLG\nSpin Field",
]
vals = list(final_vals.values())
params = list(param_counts.values())
colors = ["#1f77b4", "#7f7f7f", "#ff7f0e", "#2ca02c", "#d62728"]
bars = axes[1].bar(names_short, vals, color=colors, alpha=0.88)
axes[1].set_ylim(1.75, max(vals) + 0.12)
axes[1].set_title("Exp 2C-2: Final Val Loss (All-Spherical LLG vs. Standard MLP)")
axes[1].set_ylabel("Final validation loss (lower is better)")
axes[1].grid(axis="y", alpha=0.3)
for bar, v, p in zip(bars, vals, params):
    axes[1].text(bar.get_x() + bar.get_width()/2, v + 0.015, f"{v:.3f}\n({p:.2f}M)", ha="center", va="bottom", fontsize=8.5)

plt.tight_layout()
plt.savefig("r2c_anisotropy.png", dpi=150, bbox_inches="tight")
plt.close()
print("SUMMARY_R2C:", {k: round(v, 3) for k, v in final_vals.items()})
print("DONE_R2C")
