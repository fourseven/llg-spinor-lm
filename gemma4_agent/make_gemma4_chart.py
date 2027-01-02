"""Generate 4-panel Gemma 4 E2B Direct-Audio + S^2 Graft A/B Summary Chart."""

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("/Users/mathew/Development/llg-spinor-lm/gemma4_agent/results")
stock = json.load(open(ROOT / "stock_gemma4_mlx.json"))
arm1 = json.load(open(ROOT / "ft_lora_gemma4_mlx.json"))
arm2 = json.load(open(ROOT / "ft_s2_gemma4_mlx.json"))
ip1 = json.load(open(ROOT / "ft_lora_iphone12pro_mlx.json"))
ip2 = json.load(open(ROOT / "ft_s2_iphone12pro_mlx.json"))
s2_t4 = json.load(open(ROOT / "gemma4_s2_t4_check.json"))

fig, axes = plt.subplots(2, 2, figsize=(15.0, 10.0), dpi=160)
fig.patch.set_facecolor("#ffffff")

# ---- Panel A: Eval-400 Bucketed AST (Stock vs Arm 1 LoRA vs Arm 2 LoRA+S^2) ----
ax = axes[0, 0]
buckets = ["easy", "medium", "hard_multistep", "abstain"]
blbls = ["Easy\n(1-3 tools)", "Medium\n(4+ / parallel)", "Hard\n(multi-step)", "Abstain\n(no tool)"]
x = np.arange(len(buckets))
w = 0.24
for idx, (lbl, d, col) in enumerate([
    (f"Stock Gemma 4 E2B ({stock['eval_400']['overall_ast_acc']:.1f}%)", stock, "#9ca3af"),
    (f"Arm 1: Frozen-Audio LoRA ({arm1['eval_400']['overall_ast_acc']:.1f}%)", arm1, "#2563eb"),
    (f"Arm 2: LoRA + Mars-v4 S² Graft ({arm2['eval_400']['overall_ast_acc']:.1f}%)", arm2, "#7c3aed"),
]):
    vals = [d["eval_400"]["buckets"][b]["ast_acc"] for b in buckets]
    bars = ax.bar(x + (idx - 1) * w, vals, width=w, label=lbl, color=col, alpha=0.92)
    for b_bar, v in zip(bars, vals):
        ax.text(b_bar.get_x() + b_bar.get_width() / 2, v + 1.2, f"{v:.0f}%", ha="center", fontsize=7.5, fontweight="bold")
ax.set_xticks(x); ax.set_xticklabels(blbls, fontsize=9)
ax.set_ylim(0, 112); ax.set_ylabel("Strict AST Exact Match (%)")
ax.set_title("A. Eval-400 (0% Tool-Set Overlap) — MLX 4-Bit Live on M1 Pro")
ax.grid(axis="y", alpha=0.25); ax.legend(fontsize=8.2, loc="upper left")

# ---- Panel B: Cross-Suite + Live Spoken Audio-In Comparison ----
ax = axes[0, 1]
suites = ["8-WAV Audio\nTool Name", "8-WAV Audio\nStrict AST", "Exa+iOS 40\nTool Name", "Exa+iOS 40\nStrict AST", "Dev Agent 40\nStrict AST"]
xs = np.arange(len(suites))
w2 = 0.20
rows = [
    ("Stock (3.42 GB)", [stock["live_audio_8"]["name_acc"], stock["live_audio_8"]["ast_acc"], stock["exa_ios_40"]["overall_name_acc"], stock["exa_ios_40"]["overall_ast_acc"], stock["local_agent_40"]["overall_ast_acc"]], "#9ca3af"),
    ("Arm 1 LoRA (3.42 GB)", [arm1["live_audio_8"]["name_acc"], arm1["live_audio_8"]["ast_acc"], arm1["exa_ios_40"]["overall_name_acc"], arm1["exa_ios_40"]["overall_ast_acc"], arm1["local_agent_40"]["overall_ast_acc"]], "#2563eb"),
    ("Arm 2 LoRA+S² (3.43 GB)", [arm2["live_audio_8"]["name_acc"], arm2["live_audio_8"]["ast_acc"], arm2["exa_ios_40"]["overall_name_acc"], arm2["exa_ios_40"]["overall_ast_acc"], arm2["local_agent_40"]["overall_ast_acc"]], "#7c3aed"),
    ("iPhone 12 Pro S² (2.23 GB)", [ip2["live_audio_8"]["name_acc"], ip2["live_audio_8"]["ast_acc"], ip2["exa_ios_40"]["overall_name_acc"], ip2["exa_ios_40"]["overall_ast_acc"], ip2["local_agent_40"]["overall_ast_acc"]], "#10b981"),
]
for idx, (lbl, vals, col) in enumerate(rows):
    ax.bar(xs + (idx - 1.5) * w2, vals, width=w2, label=lbl, color=col, alpha=0.92)
ax.set_xticks(xs); ax.set_xticklabels(suites, fontsize=8.3)
ax.set_ylim(0, 115); ax.set_ylabel("Accuracy (%)")
ax.set_title("B. Live Direct Audio-In (Zero STT) + Exa/iOS & Dev Agent Suites")
ax.grid(axis="y", alpha=0.25); ax.legend(fontsize=7.8, loc="lower right", ncol=2)

# ---- Panel C: Mode-Aware max_entropy Selective Accuracy Curve (Eval-400) ----
ax = axes[1, 0]
esc = [0, 10, 20, 30]
for lbl, d, col, ls in [
    (f"Stock (AUROC={stock['eval_400']['pred_tool_max_entropy_auroc']:.3f})", stock, "#9ca3af", ":"),
    (f"Arm 1 LoRA (AUROC={arm1['eval_400']['pred_tool_max_entropy_auroc']:.3f})", arm1, "#2563eb", "-"),
    (f"Arm 2 LoRA+S² (AUROC={arm2['eval_400']['pred_tool_max_entropy_auroc']:.3f})", arm2, "#7c3aed", "--"),
]:
    ys = [d["eval_400"]["pred_tool_selective_acc"][f"esc_{p}pct_kept_acc"] for p in esc]
    ax.plot(esc, ys, linestyle=ls, marker="o", lw=2.3, ms=6.5, color=col, label=lbl)
    ax.text(30.4, ys[-1], f"{ys[-1]:.1f}%", va="center", fontsize=8.3, color=col, fontweight="bold")
ax.set_xlim(-1, 34); ax.set_ylim(68, 99)
ax.set_xlabel("Escalation Rate on Predicted <|tool_call> (%)")
ax.set_ylabel("Local Kept Strict AST Accuracy (%)")
ax.set_title("C. Free Mode-Aware Peak-Entropy Escalation (Eval-400)")
ax.grid(alpha=0.25); ax.legend(fontsize=8.3, loc="lower right")

# ---- Panel D: D'Alembert S^2 Adaptive Halting Steps (Zero Difficulty Labels!) ----
ax = axes[1, 1]
h_buckets = ["easy", "medium", "hard_multistep", "abstain"]
h_lbls = ["Easy", "Medium", "Hard\nMulti-Step", "Abstain\n(Safety Gate)"]
xh = np.arange(len(h_buckets))
s_08 = [s2_t4["exa_ios_40_eps0.08"]["buckets"][b]["avg_steps"] for b in h_buckets]
s_04 = [s2_t4["exa_ios_40_eps0.04"]["buckets"][b]["avg_steps"] for b in h_buckets]
b1 = ax.bar(xh - 0.18, s_08, width=0.34, color="#10b981", label="Adaptive Halt eps=0.08 (92.5% AST, -31% ticks)")
b2 = ax.bar(xh + 0.18, s_04, width=0.34, color="#7c3aed", label="Adaptive Halt eps=0.04 (92.5% AST, -12% ticks)")
ax.axhline(6.0, color="#6b7280", ls="--", lw=1.2, label="Fixed Full Depth (6.0 ticks, 92.5% AST)")
for bars_grp in (b1, b2):
    for bb in bars_grp:
        v = bb.get_height()
        ax.text(bb.get_x() + bb.get_width() / 2, v + 0.12, f"{v:.2f}", ha="center", fontsize=8.2, fontweight="bold")
ax.set_xticks(xh); ax.set_xticklabels(h_lbls, fontsize=9)
ax.set_ylim(0, 7.1); ax.set_ylabel("Mean S² Cayley-Möbius Ticks")
ax.set_title("D. Zero-Supervision D'Alembert S² Adaptive Compute (Exa+iOS 40)")
ax.grid(axis="y", alpha=0.25); ax.legend(fontsize=8.0, loc="lower right")

fig.suptitle("Gemma 4 E2B Direct-Audio iOS Agent: Stock vs. Frozen-Audio LoRA vs. Mars-v4 S² Graft (Apple M1 Pro MLX)",
             fontsize=13.0, fontweight="bold", y=0.995)
plt.tight_layout(rect=[0, 0, 1, 0.97])
out_png = ROOT / "gemma4_s2_ab_summary.png"
plt.savefig(out_png, bbox_inches="tight")
print(f"Saved {out_png}")
