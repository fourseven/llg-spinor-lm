"""Static figures from audited results. All text is rendered as part of the PNG."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.ticker import MaxNLocator

OUT = Path("results/r11_ttt_vs_3tier")
COLORS = ["#81B9FF", "#59E1B8", "#FFD184", "#D3A0FF"]
NAMES = ["Decay", "3-Tier", "TTT-Linear", "TTT-MLP"]
MODES = ["llama_decay", "llama_3tier", "llama_ttt_linear", "llama_ttt_mlp"]
LENS = ["256", "512", "1024", "2048"]
BG = "#0B121E"
INK = "#F3F6FC"
MUTED = "#ABBBD0"
LINES = "#2A394E"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "figure.facecolor": BG,
        "axes.facecolor": BG,
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "font.size": 11,
        "axes.axisbelow": True,
    }
)


def canvas(tag, title, sub):
    f = plt.figure(figsize=(14, 7.6))
    f.text(
        0.054,
        0.932,
        "ROUND 11     /     " + tag,
        fontsize=10,
        color=COLORS[1],
        weight="bold",
    )
    f.text(0.054, 0.85, title, fontsize=24, weight="bold")
    f.text(0.054, 0.799, sub, fontsize=12, color=MUTED)
    return f


def save(f, name, foot):
    f.text(0.054, 0.052, foot, fontsize=10.5, color=MUTED)
    f.canvas.draw()
    bounds = f.bbox
    for label in f.findobj(matplotlib.text.Text):
        if label.get_visible() and label.get_text():
            box = label.get_window_extent(f.canvas.get_renderer())
            if box.width and box.height:
                assert bounds.contains(box.x0, box.y0) and bounds.contains(
                    box.x1, box.y1
                ), label.get_text()
    f.savefig(OUT / name, dpi=170)
    plt.close(f)


def title(ax, s):
    ax.set_title(s, loc="left", weight="bold", pad=17, fontsize=14, color=INK)


def wiki(out):
    f = canvas(
        "01     /     WIKITEXT-103",
        "Does longer context improve next-token prediction?",
        "Validation perplexity   ·   Lower is better   ·   12,288,000 sampled tokens per model   ·   28,980,516 parameters",
    )
    rows = out["wiki"]
    ax = f.add_axes([0.09, 0.21, 0.365, 0.46])
    title(ax, "Seed 42   /   context sweep")
    for i, m in enumerate(MODES):
        vals = [rows[m + "_42"]["fixed"][t]["ppl"] for t in LENS]
        # Offset the four point markers in each length category for readability.
        ax.plot(
            np.arange(4) + (i - 1.5) * 0.079,
            vals,
            color=COLORS[i],
            lw=2,
            marker="os^D"[i],
            ms=6,
            markeredgecolor=BG,
        )
    ax.grid(axis="y", color=LINES)
    ax.set_xticks(range(4), ["256", "512", "1,024", "2,048"])
    ax.set_xlabel("Context length (tokens)", labelpad=10)
    ax.tick_params(pad=7)
    ax.set_xlim(-0.26, 3.26)
    ax.set_ylabel("Perplexity", labelpad=10)
    ax.yaxis.set_major_locator(MaxNLocator(6))
    tab = f.add_axes([0.515, 0.153, 0.44, 0.517])
    title(tab, "Perplexity by seed and context length")
    tab.set_xlim(0, 1)
    tab.set_ylim(8.2, -0.95)
    tab.axis("off")
    cols = [0.49, 0.65, 0.81, 0.985]
    for pos, label in zip(
        [0.0, 0.114, *cols], ["Seed", "Model", "256", "512", "1,024", "2,048"]
    ):
        tab.text(
            pos,
            -0.43,
            label,
            color=MUTED,
            va="center",
            ha="left" if pos < 0.4 else "right",
            fontsize=10,
        )
    y = 0
    for seed in [42, 43]:
        for i, m in enumerate(MODES):
            k = m + "_" + str(seed)
            if k not in rows:
                continue
            tab.axhline(y, color=LINES, lw=1)
            tab.text(0.0, y + 0.5, str(seed), va="center", color=MUTED)
            tab.text(
                0.114, y + 0.5, NAMES[i], color=COLORS[i], weight="bold", va="center"
            )
            for t, col in zip(LENS, cols):
                tab.text(
                    col,
                    y + 0.5,
                    f"{rows[k]['fixed'][t]['ppl']:.2f}",
                    va="center",
                    ha="right",
                    fontsize=11,
                    weight="bold" if i == 1 else "normal",
                )
            y += 1
        tab.axhline(y, color=LINES, lw=1)
        y += 0.45
    save(
        f,
        "01_wikitext_extrapolation.png",
        "Same 80 spans of 256 targets at every length. Seed 43 repeats the TTT variant with lower seed-42 perplexity at 2,048 tokens.",
    )


def synthetic(out):
    f = canvas(
        "02     /     SYNTHETIC MEMORY",
        "One binding versus four successive values",
        "Held-out accuracy   ·   Higher is better   ·   256 queries per cell   ·   60 seconds of training per model at 256 tokens",
    )
    for j, key in enumerate(["copy", "overwrite"]):
        ax = f.add_axes([0.052 + 0.466 * j, 0.175, 0.43, 0.495])
        title(
            ax,
            ["B1   /   Recall the only value", "B2   /   Recall the latest value"][j],
        )
        ax.set_xlim(-1.45, 4)
        ax.set_ylim(4.05, -0.58)
        ax.axis("off")
        for col, t in enumerate(LENS):
            ax.text(
                col + 0.5, -0.25, f"{int(t):,}", ha="center", va="center", color=MUTED
            )
        for i, m in enumerate(MODES):
            ax.text(
                -1.43, i + 0.5, NAMES[i], color=COLORS[i], va="center", weight="bold"
            )
            for col, t in enumerate(LENS):
                v = out["synthetic"][m]["scores"][t][key]
                frac = v / 256
                color = (1 - frac) * np.array(to_rgb("#17263B")) + frac * np.array(
                    to_rgb("#50D9BB")
                )
                ink = BG if frac > 0.52 else INK
                ax.add_patch(
                    plt.Rectangle((col + 0.02, i + 0.02), 0.96, 0.96, color=color)
                )
                ax.text(
                    col + 0.5,
                    i + 0.394,
                    f"{100 * frac:.1f}%",
                    ha="center",
                    va="center",
                    fontsize=12,
                    color=ink,
                    weight="bold",
                )
                ax.text(
                    col + 0.5,
                    i + 0.715,
                    f"{v}/256",
                    ha="center",
                    va="center",
                    fontsize=9.2,
                    color=ink,
                    alpha=0.85,
                )
    save(
        f,
        "02_entity_tracking_vs_copy.png",
        "Columns show context length in tokens. A uniform guess among 32 values scores 3.125%. The latest write in B2 is closer to the query than in B1.",
    )


def pareto(out):
    f = canvas(
        "03     /     TESLA T4",
        "What buys the lowest perplexity in the same time?",
        "WikiText-103 at 2,048 tokens   ·   Seed 42   ·   Lower and farther left is better",
    )
    ax = f.add_axes([0.093, 0.222, 0.455, 0.467])
    rows = out["wiki"]
    t = out["target_s"]
    ax.axvline(t, color=MUTED, ls=(0, (3, 4)), lw=1)
    tab = f.add_axes([0.595, 0.215, 0.36, 0.483])
    tab.set_xlim(0, 1)
    tab.set_ylim(4.7, -0.9)
    tab.axis("off")
    title(tab, "Scores at the time budget")
    for x, label in [(0, "Model"), (0.55, "Steps"), (0.78, "Seconds"), (0.995, "PPL")]:
        tab.text(
            x,
            -0.38,
            label,
            color=MUTED,
            ha="left" if not x else "right",
            va="center",
            fontsize=10,
        )
    for i, m in enumerate(MODES):
        base = rows[m + "_42"]
        match = rows[out["time_rows"][m]]
        p = [(r["train_s"], r["fixed"]["2048"]["ppl"]) for r in (base, match)]
        ax.plot(*zip(*p), color=COLORS[i], lw=1.4, alpha=0.65)
        ax.scatter(
            *p[0],
            s=100,
            marker="o",
            color=BG,
            edgecolors=COLORS[i],
            linewidths=2,
            zorder=4,
        )
        ax.scatter(
            *p[1],
            s=66,
            marker="D",
            color=COLORS[i],
            edgecolors=BG,
            linewidths=0.7,
            zorder=5,
        )
        y = i + 0.45
        tab.axhline(i - 0.04, color=LINES, lw=1)
        tab.text(0, y, NAMES[i], color=COLORS[i], weight="bold", va="center")
        for x, s in [
            (0.55, f"{match['steps']:,}"),
            (0.78, f"{p[1][0]:.2f}"),
            (0.995, f"{p[1][1]:.2f}"),
        ]:
            tab.text(x, y, s, ha="right", va="center")
    tab.axhline(3.96, color=LINES, lw=1)
    ax.grid(color=LINES)
    ax.tick_params(pad=7)
    ax.set_xlabel("Training time (seconds)", labelpad=10)
    ax.set_ylabel("Perplexity", labelpad=10)
    ax.margins(x=0.09, y=0.14)
    ax.xaxis.set_major_locator(MaxNLocator(6))
    ax.yaxis.set_major_locator(MaxNLocator(6))
    f.text(0.094, 0.112, "○   1,500 steps        ◆   Time budget", fontsize=11.5)
    f.text(
        0.595,
        0.112,
        f"Target   {t:.3f} s   ·   Slower TTT at 1,500 steps",
        fontsize=11.5,
    )
    save(
        f,
        "03_pareto_wallclock_vs_ppl.png",
        "The clock includes scheduled validation and excludes the final context sweep. Lines connect measured budgets for each model.",
    )


if __name__ == "__main__":
    metrics = json.loads((OUT / "metrics.json").read_text())
    wiki(metrics)
    synthetic(metrics)
    pareto(metrics)
