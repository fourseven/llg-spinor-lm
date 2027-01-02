"""Generate publication-grade 4-panel overnight summary figure for tiny_tool_router."""

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("/Users/mathew/Development/llg-spinor-lm/tiny_tool_router/results")

arm0 = json.load(open(ROOT / "arm0_baseline.json"))
arms = json.load(open(ROOT / "train_arms_summary.json"))
quant = json.load(open(ROOT / "quant_and_escalation.json"))
mlx = json.load(open(ROOT / "mlx_m1pro_bench.json"))
n2 = json.load(open(ROOT / "neutrino2_teacher_low.json"))
pcache = json.load(open(ROOT / "prefix_cache_bench.json"))

fig, axes = plt.subplots(2, 2, figsize=(15.0, 10.2), dpi=160)
fig.patch.set_facecolor("#ffffff")

# ---- Panel A: Bucketed AST Accuracy ----
ax = axes[0, 0]
buckets = ["easy", "medium", "hard_multistep", "abstain"]
blbls = ["Easy\n(1-3 tools)", "Medium\n(4+ / parallel)", "Hard\n(multi-step)", "Abstain\n(no tool)"]
x = np.arange(len(buckets))
w = 0.16

series = [
    ("Base Qwen3-0.6B (60.8%)", [arm0["buckets"][b]["ast_acc"] for b in buckets], "#9ca3af"),
    ("Neutrino-2 26B low (65.0%*)", [n2["eval60_stratified"]["buckets"][b]["ast_acc"] for b in buckets], "#f59e0b"),
    ("Arm 1: SFT-LoRA FP16 (84.5%)", [arms["sft_lora"]["full"]["buckets"][b]["ast_acc"] for b in buckets], "#2563eb"),
    ("Arm 2: D'Alembert S² (82.8%)", [arms["dalembert_s2_loop"]["full"]["buckets"][b]["ast_acc"] for b in buckets], "#7c3aed"),
    ("Deployed MLX 4-bit 331MB (80.0%)", [mlx["eval_400"]["buckets"][b]["ast_acc"] for b in buckets], "#10b981"),
]
for idx, (lbl, vals, col) in enumerate(series):
    ax.bar(x + (idx - 2) * w, vals, width=w, label=lbl, color=col, alpha=0.92)
ax.set_xticks(x)
ax.set_xticklabels(blbls, fontsize=9)
ax.set_ylim(0, 114)
ax.set_ylabel("Strict AST Exact Match (%)")
ax.set_title("A. Zero-CoT Tool-Calling AST Accuracy (0% Tool-Set Overlap)")
ax.grid(axis="y", alpha=0.25)
ax.legend(fontsize=7.8, loc="upper left", ncol=1, framealpha=0.92)

# ---- Panel B: Quantization Audit ----
ax = axes[0, 1]
q_lbls = [
    "FP16\n(1,192 MB)",
    "VF+FWHT\nINT4 (296 MB)",
    "MLX 4-bit\ng64 (331 MB)",
    "Raw Sym\nINT4 (296 MB)",
    "VF+FWHT\nINT3 (243 MB)",
    "Raw Sym\nINT3 (243 MB)",
]
q_vals = [
    arms["sft_lora"]["full"]["overall_ast_acc"],
    quant["vf_int4"]["overall_ast_acc"],
    mlx["eval_400"]["overall_ast_acc"],
    quant["raw_int4"]["overall_ast_acc"],
    quant["vf_int3"]["overall_ast_acc"],
    quant["raw_int3"]["overall_ast_acc"],
]
q_cols = ["#2563eb", "#059669", "#10b981", "#f97316", "#ef4444", "#dc2626"]
xq = np.arange(len(q_lbls))
bars = ax.bar(xq, q_vals, color=q_cols, alpha=0.92, width=0.62)
for b, v in zip(bars, q_vals):
    ax.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.1f}%", ha="center", fontsize=8.8, fontweight="bold")
ax.annotate("+24.3 pp\nVierbein win!", xy=(1, 80.75), xytext=(2.6, 94),
            arrowprops=dict(arrowstyle="->", color="#059669", lw=1.5),
            fontsize=8.5, fontweight="bold", color="#059669", ha="center")
ax.set_xticks(xq)
ax.set_xticklabels(q_lbls, fontsize=8.2)
ax.set_ylim(0, 108)
ax.set_ylabel("Eval-400 Strict AST Match (%)")
ax.set_title("B. Sub-400 MB Quantization: Vierbein+FWHT vs Raw & MLX 4-bit")
ax.grid(axis="y", alpha=0.25)

# ---- Panel C: Mode-Aware max_entropy Escalation Curve ----
ax = axes[1, 0]
esc_pcts = [0, 10, 15, 20, 25, 30]
tool_sel = [mlx["eval_400"]["pred_tool_selective_acc"][f"esc_{p}pct_kept_acc"] for p in esc_pcts]
naive_sel = [mlx["eval_400"]["selective_acc"][f"esc_{p}pct_kept_acc"] for p in esc_pcts]
# Combined overall kept accuracy when escalating only high-max_entropy tool calls (abstain stays 96% local!)
comb_sel = []
n_t = mlx["eval_400"]["pred_tool_n"]
n_a = 400 - n_t
a_acc = 96.0
for p, t_acc in zip(esc_pcts, tool_sel):
    kept_t = n_t * (1.0 - p / 100.0)
    comb_sel.append((kept_t * t_acc + n_a * a_acc) / (kept_t + n_a))

ax.plot(esc_pcts, tool_sel, "-o", color="#10b981", lw=2.4, ms=6.5,
        label=f"Mode-Aware max_entropy (<tool_call> only, AUROC={mlx['eval_400']['pred_tool_max_entropy_auroc']:.3f})")
ax.plot(esc_pcts, comb_sel, "--s", color="#2563eb", lw=2.2, ms=6.0,
        label="Combined Local Kept AST (Tool + 96% Abstain)")
ax.plot(esc_pcts, naive_sel, ":^", color="#ef4444", lw=1.8, ms=6.0,
        label=f"Naive Unseparated mean_entropy (AUROC={mlx['eval_400']['mean_entropy_auroc']:.3f})")
for p, v in zip([0, 15, 30], [tool_sel[0], tool_sel[2], tool_sel[5]]):
    ax.text(p, v - 3.6, f"{v:.1f}%", ha="center", fontsize=8.3, color="#047857", fontweight="bold")
for p, v in zip([0, 20, 30], [comb_sel[0], comb_sel[3], comb_sel[5]]):
    ax.text(p, v + 1.5, f"{v:.1f}%", ha="center", fontsize=8.3, color="#1d4ed8", fontweight="bold")
ax.set_xlabel("Escalation Rate on Predicted Tool Calls (%)")
ax.set_ylabel("Local Kept Strict AST Accuracy (%)")
ax.set_ylim(66, 100)
ax.set_title("C. Free Mode-Aware Escalation Curve (MLX 4-bit, 331 MB)")
ax.grid(alpha=0.25)
ax.legend(fontsize=8.0, loc="lower right", framealpha=0.92)

# ---- Panel D: Live Apple M1 Pro Latency Comparison (log scale) ----
ax = axes[1, 1]
lat_lbls = [
    "Neutrino-2 26B\nEval60 (4.84 GB)",
    "Neutrino-2 26B\nAgent40 (4.84 GB)",
    "MLX 4-bit Cold\nEval400 (331 MB)",
    "MLX 4-bit Cold\nAgent40 (331 MB)",
    "MLX 4-bit Warm\nTotal (331 MB)",
    "MLX 4-bit Warm\nTTFT (331 MB)",
]
lat_vals = [
    n2["eval60_stratified"]["median_ms"],
    n2["local_agent40"]["median_ms"],
    mlx["eval_400"]["median_total_ms"],
    pcache["cold_median_total_ms"],
    pcache["warm_median_total_ms"],
    pcache["warm_median_ttft_ms"],
]
lat_cols = ["#f59e0b", "#d97706", "#3b82f6", "#2563eb", "#10b981", "#059669"]
xl = np.arange(len(lat_lbls))
bars = ax.bar(xl, lat_vals, color=lat_cols, alpha=0.92, width=0.62)
ax.set_yscale("log")
for b, v in zip(bars, lat_vals):
    lbl = f"{v/1000:.1f}s" if v >= 1000 else f"{v:.0f}ms"
    ax.text(b.get_x() + b.get_width() / 2, v * 1.18, lbl, ha="center", fontsize=8.8, fontweight="bold")
ax.set_xticks(xl)
ax.set_xticklabels(lat_lbls, fontsize=8.0)
ax.set_ylim(5, 35000)
ax.set_ylabel("Median Latency on Apple M1 Pro (ms, log scale)")
ax.set_title("D. Live Apple M1 Pro Latency: 331 MB MLX Router vs 4.84 GB Neutrino-2")
ax.grid(axis="y", which="both", alpha=0.25)

fig.suptitle("Overnight Tiny Zero-CoT Tool Router (331 MB MLX 4-bit on Apple M1 Pro) — Full Evaluation",
             fontsize=13.5, fontweight="bold", y=0.995)
plt.tight_layout(rect=[0, 0, 1, 0.97])
out_path = ROOT / "overnight_summary.png"
plt.savefig(out_path, bbox_inches="tight")
print(f"Saved chart to {out_path}")
