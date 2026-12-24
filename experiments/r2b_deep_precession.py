"""Round 2B: Precession Without MLPs — Deep 16-Layer Pure Spherical LLG."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from r2_common import (
    get_device, llg_step, load_tinyshakespeare, measure_depth_geometry, train_model,
)

torch.manual_seed(42)
np.random.seed(42)
device = get_device()
train_data, val_data, vocab_size, stoi, itos = load_tinyshakespeare()


class PureLLGBlock(nn.Module):
    def __init__(self, d_model, n_heads, gamma_mode="learnable", dt=0.35):
        super().__init__()
        self.n_spins = d_model // 3
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.dt = dt
        self.gamma_mode = gamma_mode

        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.H_bias = nn.Parameter(torch.zeros(1, 1, self.n_spins, 3))
        self.raw_lam = nn.Parameter(torch.full((1, 1, self.n_spins, 1), 0.55))

        if gamma_mode == "zero":
            self.register_buffer("gamma", torch.zeros(1, 1, self.n_spins, 1))
        elif gamma_mode == "learnable":
            self.gamma = nn.Parameter(0.3 * torch.randn(1, 1, self.n_spins, 1))
        elif gamma_mode == "strong":
            # Initialize in strong underdamped precession regime (|gamma| ~ 1.5, random signs)
            signs = torch.sign(torch.randn(1, 1, self.n_spins, 1))
            signs[signs == 0] = 1.0
            self.gamma = nn.Parameter(1.5 * signs)
        else:
            raise ValueError(gamma_mode)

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
        gamma = 0.0 if self.gamma_mode == "zero" else self.gamma
        m_next = llg_step(m, H_eff, gamma=gamma, lam=F.softplus(self.raw_lam), dt=self.dt, noise_std=noise_std)
        return m_next.view(B, T, D)


class DeepPureLLGLM(nn.Module):
    def __init__(self, vocab_size, block_size=128, d_model=192, n_heads=4, n_layers=16, gamma_mode="learnable", dt=0.35):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(block_size, d_model)
        self.blocks = nn.ModuleList([
            PureLLGBlock(d_model, n_heads, gamma_mode=gamma_mode, dt=dt) for _ in range(n_layers)
        ])
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, idx, targets=None, noise_std=0.0, return_hidden=False):
        B, T = idx.shape
        x = self.tok_emb(idx) + self.pos_emb(torch.arange(T, device=idx.device))
        hiddens = [x.detach()] if return_hidden else None
        for blk in self.blocks:
            x = blk(x, noise_std=noise_std)
            if return_hidden:
                hiddens.append(x.detach())
        logits = self.lm_head(self.ln_f(x))
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1)) if targets is not None else None
        if return_hidden:
            return logits, loss, hiddens
        return logits, loss


ITERS = 700
DEPTH = 16
models = {}
hists = {}
for label, gmode in [
    ("16L Pure LLG — Overdamped (gamma=0)", "zero"),
    ("16L Pure LLG — Learnable Precession", "learnable"),
    ("16L Pure LLG — Strong Precession (|gamma|~1.5)", "strong"),
]:
    torch.manual_seed(42)
    m = DeepPureLLGLM(vocab_size, n_layers=DEPTH, gamma_mode=gmode, dt=0.35)
    m, h = train_model(m, label, train_data, val_data, device, max_iters=ITERS, lr=1.2e-3)
    models[label] = m
    hists[label] = h

fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.6))
for label, h in hists.items():
    axes[0].plot(h["step"], h["val_loss"], marker="o", label=label)
axes[0].set_title("Exp 2B-1: 16-Layer MLP-Free Pure LLG Val Loss")
axes[0].set_xlabel("Training step")
axes[0].set_ylabel("Validation loss")
axes[0].legend(fontsize=8.5)
axes[0].grid(alpha=0.3)

for label, m in models.items():
    g = measure_depth_geometry(m, train_data, val_data, device)
    layers = list(range(len(g["mean_cos"])))
    axes[1].plot(layers, g["mean_cos"], marker="o", markersize=4, label=label)
    axes[2].plot(layers, g["eff_rank"], marker="o", markersize=4, label=label)
    print(f"GEOM {label} | final cos={g['mean_cos'][-1]:.3f}, min_rank={min(g['eff_rank']):.1f}, final_rank={g['eff_rank'][-1]:.1f}")

axes[1].set_title("Exp 2B-2: Token Cosine Similarity (0..16L)")
axes[1].set_xlabel("Layer")
axes[1].set_ylabel("Mean pairwise cosine sim")
axes[1].legend(fontsize=8.5)
axes[1].grid(alpha=0.3)

axes[2].set_title("Exp 2B-3: Effective Rank Across 16 Pure-LLG Layers")
axes[2].set_xlabel("Layer")
axes[2].set_ylabel("Effective rank")
axes[2].legend(fontsize=8.5)
axes[2].grid(alpha=0.3)

plt.tight_layout()
plt.savefig("r2b_deep_precession.png", dpi=150, bbox_inches="tight")
plt.close()

for label in ["16L Pure LLG — Learnable Precession", "16L Pure LLG — Strong Precession (|gamma|~1.5)"]:
    m = models[label]
    ratios = [round((b.gamma.detach().abs() / F.softplus(b.raw_lam).detach()).mean().item(), 2) for b in m.blocks]
    print(f"Learned |gamma|/lambda across 16 layers ({label}): {ratios}")
print("DONE_R2B")
