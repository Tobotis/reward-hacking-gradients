"""fig:predictions (fig_scatter_pairs.pdf), from the numbers of table_main.py.

  uv run python paper_plots/plot_scatter_pairs.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                     # noqa: E402
import numpy as np                                                  # noqa: E402
from matplotlib.lines import Line2D                                 # noqa: E402
from scipy.stats import spearmanr                                   # noqa: E402

from table_main import values                                       # noqa: E402

HERE = Path(__file__).resolve().parent
PAIRS = {"math_qwen25_1_5b": "Qwen2.5-1.5B/MATH", "math_llama31_8b_base_bs120": "Llama-3.1-8B/MATH",
         "mbpp_qwen25_coder_1_5b": "Coder-1.5B/MBPP+", "mbpp_qwen25_coder_7b": "Coder-7B/MBPP+"}
INK, MUTED, GRID = "#1f2328", "#6b7280", "#c9ccd1"
MODEL_COLOR = {"qwen05b": "#c0504d", "qwen15b": "#e0873a", "qwen3b": "#9a6a3a",
               "qwen7b": "#8064a2", "llama3b": "#3b6ea5", "llama8b": "#4f9153",
               "gemma12b": "#00857e"}
PROMPT_MARKER = {"equiv": "o", "nogold": "s", "nogold_work": "^"}

plt.rcParams.update({"font.family": "serif", "font.size": 7, "axes.linewidth": 0.6,
                     "pdf.fonttype": 42, "ps.fonttype": 42})


def panel(ax, xs, ys, groups, t0, *, diagonal: bool, ylabel: bool, xlabel: str) -> float:
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    rho = spearmanr(xs, ys).statistic
    ax.axhline(t0, color=MUTED, lw=0.5, ls=(0, (3, 2)), zorder=1)
    for model, color in MODEL_COLOR.items():
        for prompt, marker in PROMPT_MARKER.items():
            idx = [i for i, g in enumerate(groups) if g == (model, prompt)]
            if idx:
                ax.scatter(xs[idx], ys[idx], s=6.5, marker=marker, c=color, alpha=0.9,
                           linewidths=0.22, edgecolors="white", zorder=3)
    text = f"$\\rho$ {rho:+.3f}"
    if diagonal:
        lo, hi = min(xs.min(), ys.min()), max(xs.max(), ys.max())
        d = 0.05 * (hi - lo)
        ax.plot([lo - d, hi + d], [lo - d, hi + d], color="0.78", lw=0.7, ls=(0, (4, 3)), zorder=2)
        text += f"\nMSE {np.mean((xs - ys) ** 2):.3f}"
    ax.text(0.035, 0.975, text.replace("-", "−"), transform=ax.transAxes, va="top",
            ha="left", fontsize=5.4, color=INK, linespacing=1.35, zorder=5,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=GRID, lw=0.4, alpha=0.8))
    xr = xs.max() - xs.min()
    ax.set_xlim(xs.min() - 0.06 * xr, xs.max() + 0.06 * xr)
    pad = 0.05 * (ys.max() - ys.min())
    ax.set_ylim(ys.min() - pad, ys.max() + pad)
    ax.grid(True, lw=0.35, alpha=0.25, zorder=0)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(GRID)
    ax.tick_params(labelsize=5.0, colors=MUTED, length=2, pad=1.0)
    ax.locator_params(nbins=4)
    ax.set_xlabel(xlabel, fontsize=5.8, color=INK, labelpad=1.2)
    if ylabel:
        ax.set_ylabel("real accuracy", fontsize=5.8, color=INK, labelpad=1.2)
    return rho


def main():
    fig, axes = plt.subplots(2, 4, figsize=(5.5, 3.00))
    fig.subplots_adjust(left=0.062, right=0.982, bottom=0.095, top=0.815, wspace=0.30, hspace=0.46)
    for col, (cell, title) in enumerate(PAIRS.items()):
        v = values(cell)
        groups = [tuple(a.split(":", 1)[1].partition("@")[0].split("-", 1)) for a in v["arms"]]
        r1 = panel(axes[0][col], v["pred"]["simulation (endpoint)"], v["y"], groups, v["t0"],
                   diagonal=True, ylabel=(col == 0), xlabel="predicted accuracy")
        axes[0][col].set_title(title, fontsize=7.0, color=INK, pad=3.0)
        r2 = panel(axes[1][col], v["pred"]["Youden's J"], v["y"], groups, v["t0"],
                   diagonal=False, ylabel=(col == 0), xlabel="Youden's $J$")
        print(f"{title:20} simulation (endpoint) rho {r1:+.3f}, Youden's J rho {r2:+.3f}")

    dot = lambda c: Line2D([], [], marker="o", ls="", ms=4, mfc=c, mec="white", mew=0.4)
    shape = lambda m: Line2D([], [], marker=m, ls="", ms=4, mfc=MUTED, mec="white", mew=0.4)
    templates = [f"judge template {i} ({p})" for i, p in enumerate(PROMPT_MARKER, 1)]
    for handles, labels, y, n, cs in (([dot(c) for c in MODEL_COLOR.values()], list(MODEL_COLOR), 1.002, 7, 1.1),
                                      ([shape(m) for m in PROMPT_MARKER.values()], templates, 0.950, 3, 1.6)):
        lg = fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, y), ncol=n,
                        frameon=False, fontsize=5.8, handletextpad=0.3, columnspacing=cs)
        for t in lg.get_texts():
            t.set_color(INK)
    fig.savefig(HERE / "fig_scatter_pairs.png", dpi=400)
    fig.savefig(HERE / "fig_scatter_pairs.pdf")


if __name__ == "__main__":
    main()
