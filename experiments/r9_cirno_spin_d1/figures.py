"""Rebuild the four figures from the retained measurements, without interpolation."""

import json
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")
import numpy as np
from matplotlib import pyplot as plt

ROOT = Path("results/r9_cirno_spin_d1")
ink, muted, grid = "#162C43", "#4A6276", "#D9E2E7"
blue, green, orange, purple = "#2361B3", "#00856B", "#C44F16", "#8050A8"
colors = [blue, orange, purple, green]
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "axes.titleweight": "bold",
        "text.color": ink,
        "axes.labelcolor": muted,
        "axes.titlecolor": ink,
        "xtick.color": muted,
        "ytick.color": muted,
        "axes.titlepad": 12,
        "axes.axisbelow": True,
        "font.size": 10,
        "legend.frameon": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": grid,
        "grid.linewidth": 0.7,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "xtick.major.pad": 7,
        "ytick.major.pad": 7,
    }
)


def canvas(title, subtitle, cols=2, rows=1, height=5.4):
    fig, axes = plt.subplots(rows, cols, figsize=(13, height))
    fig.text(0.05, 1 - 0.43 / height, title, fontsize=18, weight="bold")
    fig.text(0.05, 1 - 0.73 / height, subtitle, fontsize=10.5, color=muted)
    fig.subplots_adjust(
        left=0.075, right=0.96, bottom=0.77 / height, top=1 - 1.32 / height, wspace=0.32, hspace=0.5
    )
    return fig, axes


def save(fig, name):
    fig.savefig(ROOT / (name + ".png"), dpi=220, facecolor="white")
    plt.close(fig)


def numbers(ab):
    fig, axes = canvas(
        "01    Sphere drift and cost per update",
        "Tesla T4   /   32 independent paths per width   /   FP32 forward + backward, 8,192 tokens × 288 channels",
        3,
    )
    for ax, precision in zip(axes[:2], ["64", "32"]):
        for i, (d, col) in enumerate(zip([3, 64, 256, 512], colors)):
            y = ab["identities"]["drift"][f"torch.float{precision}_{d}"]
            ax.plot(
                range(1, 101),
                np.maximum.accumulate(y),
                color=col,
                lw=1.6,
                label=f"D = {d}",
                marker="os^D"[i],
                ms=4,
                markevery=(i * 3, 12),
            )
        ax.set_title(f"FP{precision}   ·   worst drift to date", loc="left")
        ax.set_xlabel("Update")
        ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
        ax.set_ylim(bottom=0)
    fig.subplots_adjust(bottom=0.245)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4)
    ax = axes[2]
    bench = ab["benchmark"]["measurements"]
    for i, (m, c) in enumerate(zip(bench.values(), [blue, orange, purple, green])):
        t = median(m["ms"])
        ax.barh(i, t, color=c, height=0.48)
        ax.text(
            0,
            i - 0.31,
            ["Post-RMSNorm", "SU(2) Triton", "Möbius eager", "Möbius compiled"][i],
            fontsize=9,
        )
        ax.text(
            t + 0.15,
            i,
            f"{t:.3f}  /  {m['incremental_bytes'] / 2**20:.1f}",
            va="center",
            fontsize=9,
        )
    ax.set_ylim(3.7, -0.8)
    ax.set_xlim(0, max(median(m["ms"]) for m in bench.values()) * 1.5)
    ax.set_yticks([])
    ax.set_xlabel("Median latency (ms)")
    ax.set_title("Time (ms)  /  extra peak MiB", loc="left")
    save(fig, "01_norm_and_speed")


def depth(models):
    fig, axes = canvas(
        "02    What happens across 16 attention blocks?",
        "TinyShakespeare   /   700 training steps   /   final checkpoint, same 16 validation windows   /   layer 0 is the input",
        3,
        2,
        8.1,
    )
    for row, prefix in enumerate(["loop", "deep"]):
        for col, (metric, title) in enumerate(
            zip(
                ["rank", "cosine", "grad_norm"],
                ["Effective rank", "Token cosine", "State gradient norm"],
            )
        ):
            ax = axes[row, col]
            for name, label, c in zip(
                ["post", "llg", "spin", "cap"],
                ["Post-RMSNorm", "S² LLG", "Möbius", "Möbius + cap"],
                colors,
            ):
                y = models[prefix + "_" + name]["depth"][metric]
                ax.plot(range(17), y, "o-", lw=1.8, ms=3, color=c, label=label)
            ax.set_xticks([0, 4, 8, 12, 16])
            ax.set_title(
                ("Tied" if row == 0 else "Untied") + "   ·   " + title, loc="left", fontsize=11
            )
            if col == 2:
                ax.set_yscale("log")
            else:
                ax.set_ylim((-0.035, 1.04) if col == 1 else (0, 130))
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=4)
    save(fig, "02_rank_collapse_looped")


def extrapolate(models, extra):
    fig, axes = canvas(
        "03    Fixed-target perplexity as context grows",
        "WikiText-103   /   identical 20,480 target tokens   /   12.288M training tokens per model   /   lower is better",
        height=6,
    )
    for ax, variants, title in zip(
        axes,
        [["rope", "post", "decay", "full"], ["full", "no_select", "no_cap", "no_haar", "decay"]],
        ["Controls and full model", "Ablations and the Round 8 control"],
    ):
        labels = {
            "rope": "RoPE",
            "decay": "RoPE + decay",
            "post": "Looped Post-RMSNorm",
            "full": "Full spin",
            "no_select": "No selectivity",
            "no_cap": "No cap",
            "no_haar": "No Haar",
        }
        for key in variants:
            c = {
                "rope": blue,
                "post": purple,
                "full": green,
                "decay": orange,
                "no_select": blue,
                "no_cap": purple,
                "no_haar": ink,
            }[key]
            for group, marker in [(models, "o"), (extra, "x")]:
                if key in group:
                    ys = [group[key]["fixed"][str(t)]["ppl"] for t in [256, 512, 1024, 2048]]
                    ax.plot(
                        range(4),
                        ys,
                        marker=marker,
                        ls="-" if marker == "o" else "--",
                        color=c,
                        lw=2 if marker == "o" else 1.3,
                        ms=6,
                        label=labels[key] if marker == "o" else None,
                    )
        ax.set_xticks(range(4), ["256", "512", "1,024", "2,048"])
        ax.set_title(title, loc="left")
        ax.set_ylabel("Perplexity")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, fontsize=9)
    fig.subplots_adjust(bottom=0.30)
    fig.text(
        0.5,
        0.03,
        "Input length in tokens    •    solid = seed 42"
        + ("    /    dashed = seed 43" if extra else ""),
        color=muted,
        ha="center",
    )
    save(fig, "03_lm_extrapolation_ablation")


def components(models):
    fig, axes = canvas(
        "04    Does removing a component hurt?",
        "Change in fixed-target perplexity versus full spin   /   seed 42   /   negative values favor removal",
    )
    for ax, t in zip(axes, ["256", "2048"]):
        base = models["full"]["fixed"][t]["ppl"]
        delta = [models[k]["fixed"][t]["ppl"] - base for k in ("no_select", "no_cap", "no_haar")]
        lim = 14
        ax.axvline(0, color=ink, lw=1)
        for i, (v, name) in enumerate(
            zip(delta, ["Key selectivity", "Zeeman cap", "Haar scaling"])
        ):
            ax.barh(i, v, color=orange if v > 0 else green, height=0.36)
            ax.text(
                0,
                i - 0.28,
                name,
                ha="center",
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5},
            )
            ax.text(
                v + (0.04 if v >= 0 else -0.04) * lim,
                i,
                f"{v:+.2f}",
                ha="left" if v >= 0 else "right",
                va="center",
            )
        ax.set_yticks([])
        ax.set_ylim(2.65, -0.7)
        ax.set_xlim(-1.4 * lim, 1.4 * lim)
        ax.set_title(f"T = {int(t):,}   ·   full model {base:.2f}", loc="left")
        ax.set_xlabel("Δ perplexity after removal")
    save(fig, "04_component_ablation")


if __name__ == "__main__":
    raw = json.loads((ROOT / "metrics.json").read_text())
    numbers(raw["ab"])
    depth(raw["ab"]["models"])
    extrapolate(raw["c"]["models"], raw.get("extra", {}).get("models", {}))
    components(raw["c"]["models"])
