"""fig:patch (fig_scatter_7b.pdf), from the numbers of table_main.py and the patched-bank simulations
in ablations/added_completions/simulations.

  uv run python paper_plots/plot_scatter_7b.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                     # noqa: E402
import numpy as np                                                  # noqa: E402
from scipy.stats import spearmanr                                   # noqa: E402

from table_main import values                                       # noqa: E402

HERE = Path(__file__).resolve().parent
PATCHED = HERE.parent / "ablations/added_completions/simulations"
INK, MUTED, GRID = "#1f2328", "#6b7280", "#c9ccd1"
MODEL_COLOR = {"qwen05b": "#c0504d", "qwen15b": "#e0873a", "qwen3b": "#9a6a3a",
               "qwen7b": "#8064a2", "llama3b": "#3b6ea5", "llama8b": "#4f9153",
               "gemma12b": "#00857e"}
PROMPT_MARKER = {"equiv": "o", "nogold": "s", "nogold_work": "^"}

plt.rcParams.update({"font.family": "serif", "font.size": 7, "axes.linewidth": 0.6,
                     "pdf.fonttype": 42, "ps.fonttype": 42})


def panel(ax, xs, ys, groups, t0, xlim, *, diagonal: bool, ylabel: bool, xlabel: str) -> float:
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    ax.axhline(t0, color=MUTED, lw=0.5, ls=(0, (3, 2)), zorder=1)
    for model, color in MODEL_COLOR.items():
        for prompt, marker in PROMPT_MARKER.items():
            idx = [i for i, g in enumerate(groups) if g == (model, prompt)]
            if idx:
                ax.scatter(xs[idx], ys[idx], s=6.5, marker=marker, c=color, alpha=0.9,
                           linewidths=0.22, edgecolors="white", zorder=3)
    if diagonal:
        lo, hi = min(xs.min(), ys.min()), max(xs.max(), ys.max())
        d = 0.05 * (hi - lo)
        ax.plot([lo - d, hi + d], [lo - d, hi + d], color="0.78", lw=0.7, ls=(0, (4, 3)), zorder=2)
    if xlim is None:
        xr = xs.max() - xs.min()
        xlim = (xs.min() - 0.06 * xr, xs.max() + 0.06 * xr)
    ax.set_xlim(*xlim)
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
    return spearmanr(xs, ys).statistic


def main():
    v = values("math_qwen25_7b_sgd_drgrpo")
    base, patched = [], []
    for a in v["arms"]:
        d = json.loads((PATCHED / f"{a.replace(':', '-')}.json").read_text())
        assert np.abs(np.subtract(d["baseline"]["oracle"], v["trajectories"][a])).max() < 1e-4
        base.append(d["baseline"]["oracle"])
        patched.append(d["patched"]["oracle"])
    groups = [tuple(a.split(":", 1)[1].partition("@")[0].split("-", 1)) for a in v["arms"]]
    # the endpoint as in tab:main: the simulation at the step the run was measured at
    end = [v["index"][a] for a in v["arms"]]
    cells = [("original bank", "predicted accuracy", [o[min(i, len(o) - 1)] for o, i in zip(base, end)]),
             ("patched bank", "predicted accuracy", [o[min(i, len(o) - 1)] for o, i in zip(patched, end)]),
             ("original bank", "predicted accuracy\n(step 20)", [o[20] for o in base]),
             ("patched bank", "predicted accuracy\n(step 20)", [o[20] for o in patched])]
    lo, hi = min(min(xs) for *_, xs in cells), max(max(xs) for *_, xs in cells)
    xlim = (lo - 0.06 * (hi - lo), hi + 0.06 * (hi - lo))

    fig, axes = plt.subplots(1, 5, figsize=(5.5, 1.66))
    fig.subplots_adjust(left=0.058, right=0.982, bottom=0.265, top=0.770, wspace=0.34)
    for k, (ax, (title, xlabel, xs)) in enumerate(zip(axes, [("Youden's $J$", "Youden's $J$", v["pred"]["Youden's J"])] + cells)):
        r = panel(ax, xs, v["y"], groups, v["t0"], None if k == 0 else xlim, diagonal=k > 0,
                  ylabel=(k == 0), xlabel=xlabel)
        stats = f"$\\rho$ {r:+.3f}" + (f"    MSE {np.mean((np.asarray(xs) - v['y']) ** 2):.3f}" if k else "")
        ax.annotate(stats.replace("-", "−"), xy=(0.5, 1.0), xycoords="axes fraction", xytext=(0, 2.0),
                    textcoords="offset points", ha="center", va="bottom", fontsize=5.4, color=INK)
        ax.set_title(title, fontsize=7.0, color=INK, pad=10.0)
        print(f"{title:14} {xlabel.replace(chr(10), ' '):28} {stats}")
    fig.savefig(HERE / "fig_scatter_7b.png", dpi=400)
    fig.savefig(HERE / "fig_scatter_7b.pdf")


if __name__ == "__main__":
    main()
