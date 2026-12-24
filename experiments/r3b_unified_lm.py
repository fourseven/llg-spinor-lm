"""Round 3B: Unified Full-Spintronic LM Showdown on TinyShakespeare (1000 steps)."""
import math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from r2_common import (
    count_params, estimate_loss, get_device, load_tinyshakespeare, train_model,
)
from r3a_recall import UnifiedLM

torch.manual_seed(42)
np.random.seed(42)
device = get_device()
train_data, val_data, vocab_size, stoi, itos = load_tinyshakespeare()
encode = lambda s: [stoi[c] for c in s]
decode = lambda ids: "".join([itos[i] for i in ids])


@torch.no_grad()
def generate_text(model, prompt="ROMEO:\n", max_new=220, temp=0.85, noise_std=0.0):
    model.eval()
    idx = torch.tensor([encode(prompt)], dtype=torch.long, device=device)
    for _ in range(max_new):
        logits, _ = model(idx[:, -128:], noise_std=noise_std)
        probs = F.softmax(logits[:, -1, :] / temp, dim=-1)
        nxt = torch.multinomial(probs, 1)
        idx = torch.cat([idx, nxt], dim=1)
    return decode(idx[0].tolist())


ITERS = 1000
configs = [
    ("1. Standard Transformer (Softmax+MLP, FP32)", dict(arch="standard"), 0.0),
    ("2. Bilinear-LLG + MLP (No Softmax, FP32)", dict(arch="spintronic", coupling="poly_decay", power=1, use_decay=True, intra_mode="mlp", strong_precession=True), 0.0),
    ("3. Full Spintronic (p=1, All-LLG No MLP, FP32)", dict(arch="spintronic", coupling="poly_decay", power=1, use_decay=True, intra_mode="spin_field", strong_precession=True), 0.0),
    ("4. Full Spintronic (p=4, All-LLG No MLP, FP32)", dict(arch="spintronic", coupling="poly_decay", power=4, use_decay=True, intra_mode="spin_field", strong_precession=True), 0.0),
    ("5. Full Spintronic (p=4, All-LLG, 2-bit+Noisy sLLG)", dict(arch="spintronic", coupling="poly_decay", power=4, use_decay=True, intra_mode="spin_field", strong_precession=True, bits=2), 0.20),
]

models = {}
hists = {}
final_clean = {}
final_noisy = {}

for name, cfg, tr_noise in configs:
    torch.manual_seed(42)
    m = UnifiedLM(vocab_size, block_size=128, d_model=192, n_heads=4, n_layers=6, **cfg)
    m, h = train_model(
        m, name, train_data, val_data, device,
        max_iters=ITERS, eval_interval=200, batch_size=64, block_size=128, lr=1e-3,
        train_noise_std=tr_noise, eval_noise_std=0.0,
    )
    models[name] = m
    hists[name] = h
    fc = estimate_loss(m, train_data, val_data, device, eval_iters=30, noise_std=0.0)["val"]
    fn = estimate_loss(m, train_data, val_data, device, eval_iters=30, noise_std=0.25)["val"]
    final_clean[name] = fc
    final_noisy[name] = fn
    print(f"FINAL {name} | clean val={fc:.3f} (ppl={math.exp(fc):.2f}) | thermal σ=0.25 val={fn:.3f} (ppl={math.exp(fn):.2f})")

fig, axes = plt.subplots(1, 2, figsize=(15, 5.2))
for name, h in hists.items():
    axes[0].plot(h["step"], h["val_loss"], marker="o", label=name)
axes[0].set_title("Exp 3B-1: Unified Spintronic LM Showdown on TinyShakespeare (1000 steps)")
axes[0].set_xlabel("Training step")
axes[0].set_ylabel("Validation loss (clean)")
axes[0].legend(fontsize=8.5)
axes[0].grid(alpha=0.3)

short = ["Std\nTransf", "Bilinear\n+MLP", "All-LLG\np=1,FP32", "All-LLG\np=4,FP32", "All-LLG\np=4,2b,sLLG"]
xp = np.arange(len(short))
w = 0.34
c_vals = [final_clean[n] for n, _, _ in configs]
n_vals = [final_noisy[n] for n, _, _ in configs]
axes[1].bar(xp - w/2, c_vals, width=w, label="Clean (σ=0.0)")
# Standard Transformer is purely digital (no magnetic field), so plot thermal-noise bars for LLG models only
axes[1].bar(xp[1:] + w/2, n_vals[1:], width=w, label="Thermal noise (σ=0.25, sLLG)")
axes[1].set_xticks(xp)
axes[1].set_xticklabels(short, fontsize=8.5)
axes[1].set_ylim(1.4, max(n_vals) + 0.15)
axes[1].set_title("Exp 3B-2: Clean vs. Thermally-Noisy Val Loss (Lower is Better)")
axes[1].set_ylabel("Validation loss")
axes[1].legend()
axes[1].grid(axis="y", alpha=0.3)
for i, (cv, nv) in enumerate(zip(c_vals, n_vals)):
    axes[1].text(i - w/2, cv + 0.015, f"{cv:.2f}", ha="center", va="bottom", fontsize=8)
    if i > 0:
        axes[1].text(i + w/2, nv + 0.015, f"{nv:.2f}", ha="center", va="bottom", fontsize=8)

plt.tight_layout()
plt.savefig("r3b_unified_lm.png", dpi=150, bbox_inches="tight")
plt.close()

print("\n--- Sample from 0-Softmax, 0-MLP, 2-bit, Thermally-Noisy Spintronic LM (at σ=0.20!) ---")
print(generate_text(models["5. Full Spintronic (p=4, All-LLG, 2-bit+Noisy sLLG)"], noise_std=0.20))
print("DONE_R3B")
