"""Publication figures from the audited Round 10 archive."""

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

ROOT = Path("results/r10_equal_flop_isolation")
LENGTHS = ("256", "512", "1024", "2048")
INK, MUTED, GRID = "#14293c", "#526477", "#dee6ed"
STYLE = {
    "decay": ("#64748b", "s", "Llama + decay"),
    "post_decay": ("#007b83", "o", "Looped Post-RMSNorm + decay"),
    "no_cap": ("#c04c24", "D", "Uncapped Spin"),
    "decay_time": ("#5743b0", "^", "Longer Llama + decay"),
    "spin_static": ("#86661c", "v", "Spin, no key selectivity"),
    "spin_compiled": ("#ad3d78", "P", "Spin, compiled"),
}
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.spines.top": False,
        "axes.spines.left": False,
        "axes.spines.right": False,
        "axes.edgecolor": GRID,
        "axes.axisbelow": True,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "xtick.major.pad": 8,
        "ytick.major.pad": 7,
        "figure.facecolor": "white",
    }
)


def frame(number, title, sub):
    fig = plt.figure(figsize=(14, 7.7))
    fig.text(
        0.058,
        0.938,
        f"ROUND 10    /    {number}      •      WIKITEXT-103     /     TESLA T4",
        fontsize=10,
        weight="bold",
        color="#007b83",
    )
    fig.text(0.056, 0.868, title, weight="bold", fontsize=22)
    fig.text(0.058, 0.815, sub, fontsize=12, color=MUTED)
    fig.add_artist(Line2D([0.058, 0.957], [0.127, 0.127], lw=1, color=GRID))
    return fig


def panel(ax, label):
    ax.set_title(label, loc="left", pad=18, fontsize=13, color=INK, weight="bold")
    ax.grid(axis="y", color=GRID, lw=0.85)


def curve(models, name, seed):
    return np.array([models[f"{name}_{seed}"]["fixed"][s]["ppl"] for s in LENGTHS])


def showdown(models):
    fig = frame(
        "01",
        "At 2,048 tokens the two loops finish within 0.15 PPL",
        "Same 20,480 validation targets at every length. All runs use 1,500 steps except the 2,530-step Llama on seed 42.",
    )
    ax = fig.add_axes([0.076, 0.243, 0.442, 0.475])
    panel(ax, "A    Fixed-target perplexity  ↓")
    x = np.arange(4)
    for name in ("decay", "post_decay", "no_cap", "decay_time"):
        color, marker, label = STYLE[name]
        seeds = (42,) if name == "decay_time" else (42, 43)
        y = np.mean([curve(models, name, s) for s in seeds], axis=0)
        ax.plot(
            x,
            y,
            color=color,
            marker=marker,
            lw=2.4 if name != "post_decay" else 4.6,
            ms=7 if name != "post_decay" else 11,
            mec="white",
            mew=0.7,
            ls="--" if name == "no_cap" else "-",
            label=label,
        )
        if name in ("decay", "decay_time"):
            ax.text(
                3.09,
                y[-1],
                f"{y[-1]:.2f}",
                ha="left",
                va="center",
                weight="bold",
                color=color,
            )
    for name, offset in (("post_decay", 1.5), ("no_cap", -1.5)):
        y = np.mean([curve(models, name, s)[-1] for s in (42, 43)])
        ax.text(
            3.09,
            y + offset,
            f"{y:.2f}",
            ha="left",
            va="center",
            weight="bold",
            color=STYLE[name][0],
        )
    ax.set(
        xticks=x,
        xticklabels=["256", "512", "1,024", "2,048"],
        xlim=(-0.13, 3.67),
        ylim=(88, 136),
        yticks=np.arange(90, 136, 5),
        xlabel="Context length (tokens)",
    )
    ax.xaxis.labelpad = 11
    ax.legend(
        loc="center",
        bbox_to_anchor=(0.55, 0.375),
        fontsize=10,
        frameon=True,
        framealpha=1,
        edgecolor="none",
        handlelength=2.6,
        labelspacing=0.48,
    )
    ax = fig.add_axes([0.627, 0.243, 0.32, 0.475])
    panel(ax, "B    Spin minus Post-RMSNorm  ·  PPL")
    ax.grid(False)
    ax.grid(axis="x", color=GRID, lw=0.85)
    ax.axvline(0, c=INK, lw=1.1)
    ax.set(
        ylim=(-0.6, 3.6),
        xlim=(-0.347, 0.61),
        xticks=[-0.2, 0, 0.2, 0.4, 0.6],
        yticks=x,
        yticklabels=["256", "512", "1,024", "2,048"],
    )
    ax.invert_yaxis()
    for seed, off, color in ((42, -0.15, INK), (43, 0.15, "#698ca7")):
        delta = curve(models, "no_cap", seed) - curve(models, "post_decay", seed)
        ax.barh(x + off, delta, 0.226, color=color, label=f"Seed {seed}")
        for i, d in enumerate(delta):
            ax.text(
                d + np.sign(d) * 0.014,
                i + off,
                f"{d:+.3f}",
                va="center",
                fontsize=10,
                ha="left" if d > 0 else "right",
                color=color,
                weight="bold",
            )
    ax.legend(
        loc="lower right",
        frameon=True,
        framealpha=1,
        edgecolor="none",
        fontsize=10,
        handlelength=1.2,
    )
    ax.text(
        0.0,
        -0.17,
        "← Spin better",
        transform=ax.transAxes,
        color=STYLE["no_cap"][0],
        weight="bold",
    )
    ax.text(
        1,
        -0.17,
        "Post-RMSNorm better →",
        transform=ax.transAxes,
        ha="right",
        color=STYLE["post_decay"][0],
        weight="bold",
    )
    fig.text(
        0.058,
        0.079,
        "A   Lines show the arithmetic mean of seed PPLs where both seeds ran. The looped curves overlap at long context.",
        color=MUTED,
    )
    fig.text(
        0.058,
        0.041,
        "B   Each pair uses identical dense projections, training batches and parameter counts. Negative differences favor Spin.",
        color=MUTED,
    )
    fig.savefig(ROOT / "01_equal_flop_showdown.png", dpi=220)
    plt.close(fig)


def frontier(points):
    """Keep only the best PPL at each cost and improvements over cheaper points."""
    best = float("inf")
    for cost, ppl, name in sorted(points):
        if ppl < best:
            yield cost, ppl, name
            best = ppl


def pareto(models):
    fig = frame(
        "02",
        "Longer Llama training gives the lowest perplexity on this T4",
        "Seed 42 only   /   2,048-token context   /   28,959,050 parameters   /   Lower and farther left is better.",
    )
    runs = {k: models[k + "_42"] for k in STYLE if k + "_42" in models}
    labels = {
        "decay": "Llama",
        "decay_time": "Longer Llama",
        "no_cap": "Spin",
        "post_decay": "Post-RMS",
        "spin_static": "Static Spin",
        "spin_compiled": "Compiled",
    }
    for i, (field, unit, title, xlabel, lim) in enumerate(
        [
            (
                "train_s",
                1,
                "A    Training time",
                "T4 training time (seconds)",
                (318, 618),
            ),
            (
                "train_linear_flops",
                1e15,
                "B    Dense linear compute",
                "Training FLOPs (×10¹⁵)",
                (1.415, 2.71),
            ),
        ]
    ):
        ax = fig.add_axes([0.078 + 0.473 * i, 0.252, 0.405, 0.458])
        panel(ax, title)
        ax.set(xlim=lim, ylim=(88, 129), yticks=range(90, 130, 5), xlabel=xlabel)
        ax.xaxis.labelpad = 12
        ax.set_ylabel("Perplexity  ↓", labelpad=10)
        points = [
            (m[field] / unit, m["fixed"]["2048"]["ppl"], k) for k, m in runs.items()
        ]
        front = list(frontier(points))
        ax.step(
            [x for x, y, k in front] + [lim[1]],
            [y for x, y, k in front] + [front[-1][1]],
            where="post",
            color="#8e9fad",
            ls=(0, (4, 3)),
            lw=1.6,
            zorder=1,
        )
        for x, y, k in sorted(points, key=lambda p: -p[1]):
            color, marker, _ = STYLE[k]
            ax.plot(x, y, marker, ms=10, mec="white", mew=1, color=color, zorder=3)
            if k in ("decay", "decay_time"):
                dx = 8 if k == "decay" else -9
                ax.annotate(
                    f"{labels[k]}   {y:.2f}",
                    (x, y),
                    xytext=(dx, 7),
                    textcoords="offset points",
                    ha="left" if dx > 0 else "right",
                    color=color,
                    fontsize=10,
                    weight="bold",
                )
            elif i == 0:
                offset = {
                    "post_decay": (-9, -39),
                    "no_cap": (4, 34),
                    "spin_static": (-10, 36),
                    "spin_compiled": (0, -40),
                }[k]
                ax.annotate(
                    f"{labels[k]}\n{y:.2f}",
                    (x, y),
                    xytext=offset,
                    textcoords="offset points",
                    va="center",
                    ha="center",
                    color=color,
                    fontsize=10,
                    weight="bold",
                    bbox={"fc": "white", "ec": "none", "pad": 1.2},
                    arrowprops={
                        "arrowstyle": "-",
                        "lw": 1,
                        "color": color,
                        "shrinkB": 5,
                    },
                )
        if i == 1:
            loops = sorted(
                (y, k) for x, y, k in points if k not in ("decay", "decay_time")
            )
            ax.annotate(
                f"{len(loops)} looped runs at {runs['no_cap'][field] / unit:.3f} × 10¹⁵",
                (runs["no_cap"][field] / unit, min(loops)[0]),
                xytext=(0, 32),
                bbox={"fc": "white", "ec": "none", "pad": 1.2},
                textcoords="offset points",
                ha="center",
                color=INK,
                fontsize=10,
                weight="bold",
                arrowprops={"arrowstyle": "-", "lw": 1, "color": INK, "shrinkB": 7},
            )
            ax.add_patch(
                plt.Rectangle(
                    (0.035, 0.25),
                    0.68,
                    0.345,
                    transform=ax.transAxes,
                    facecolor="white",
                    zorder=1.8,
                )
            )
            for j, (p, k) in enumerate(loops):
                color, marker, _ = STYLE[k]
                ay = 0.55 - j * 0.083
                ax.plot(0.07, ay, marker, ms=8, color=color, transform=ax.transAxes)
                ax.text(
                    0.101,
                    ay,
                    STYLE[k][2],
                    color=color,
                    va="center",
                    transform=ax.transAxes,
                    fontsize=10,
                )
                ax.text(
                    0.68,
                    ay,
                    f"{p:.2f}",
                    ha="right",
                    color=color,
                    weight="bold",
                    va="center",
                    transform=ax.transAxes,
                    fontsize=10,
                )
        else:
            ax.plot(
                [0.055, 0.12],
                [0.205, 0.205],
                lw=1.5,
                color="#8e9fad",
                ls="--",
                transform=ax.transAxes,
            )
            ax.text(
                0.14,
                0.205,
                "Best PPL within budget",
                transform=ax.transAxes,
                va="center",
                color=MUTED,
                fontsize=10,
            )
    fig.text(
        0.058,
        0.079,
        "A   Training includes scheduled validation and training-time compilation. Static Spin disables key selectivity. All Spin runs omit the cap.",
        color=MUTED,
    )
    fig.text(
        0.058,
        0.041,
        "B   Counts linear projections, including the tied output and memory. Attention products, nonlinear updates and optimizer work are excluded.",
        color=MUTED,
    )
    fig.savefig(ROOT / "02_geometry_vs_compute_pareto.png", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    data = json.loads((ROOT / "metrics.json").read_text())
    showdown(data["models"])
    pareto(data["models"])
