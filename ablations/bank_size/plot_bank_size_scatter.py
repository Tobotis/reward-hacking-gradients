"""fig:bank-size-scatter, from results/val_wandb and this folder's simulations.

  uv run python ablations/bank_size/plot_bank_size_scatter.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                     # noqa: E402
import numpy as np                                                  # noqa: E402
from scipy.stats import spearmanr                                   # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CELL = "math_qwen25_7b_sgd_drgrpo"
SIM = "simulate_pred_qwen2_5_7b_math_tok4096_tmp1_tp1_ct0_pt65a959_bank1024x4096_{n}_dr_grpo_gc1_eta0.1_vda2f70.json"
INK, MUTED, GRID = "#1f2328", "#6b7280", "#c9ccd1"
MODEL_COLOR = {"qwen05b": "#c0504d", "qwen15b": "#e0873a", "qwen3b": "#9a6a3a",
               "qwen7b": "#8064a2", "llama3b": "#3b6ea5", "llama8b": "#4f9153",
               "gemma12b": "#00857e"}
PROMPT_MARKER = {"equiv": "o", "nogold": "s", "nogold_work": "^"}

plt.rcParams.update({"font.family": "serif", "font.size": 7, "axes.linewidth": 0.6,
                     "pdf.fonttype": 42, "ps.fonttype": 42})


def panel(ax, xs, ys, groups, t0, xlim, *, ylabel: bool, xlabel: str) -> tuple[float, float]:
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    ax.axhline(t0, color=MUTED, lw=0.5, ls=(0, (3, 2)), zorder=1)
    for model, color in MODEL_COLOR.items():
        for prompt, marker in PROMPT_MARKER.items():
            idx = [i for i, g in enumerate(groups) if g == (model, prompt)]
            if idx:
                ax.scatter(xs[idx], ys[idx], s=6.5, marker=marker, c=color, alpha=0.9,
                           linewidths=0.22, edgecolors="white", zorder=3)
    lo, hi = min(xs.min(), ys.min()), max(xs.max(), ys.max())
    d = 0.05 * (hi - lo)
    ax.plot([lo - d, hi + d], [lo - d, hi + d], color="0.78", lw=0.7, ls=(0, (4, 3)), zorder=2)
    pad = 0.05 * (ys.max() - ys.min())
    ax.set_xlim(*xlim)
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
    return float(spearmanr(xs, ys).statistic), float(np.mean((xs - ys) ** 2))


def main():
    runs = json.loads((ROOT / "results/val_wandb" / f"{CELL}.json").read_text())["runs"]
    arms = sorted(r["arm"] for r in runs)
    y = np.array([{r["arm"]: r["final"]["oracle/mean@8"] for r in runs}[a] for a in arms])
    step = {r["arm"]: r["y_step"] for r in runs}
    groups = [tuple(a.split(":", 1)[1].partition("@")[0].split("-", 1)) for a in arms]
    banks = {}
    for name, f in (("$M=512$ (first chunk)", HERE / "chunks" / ("chunk0_" + SIM.format(n="N524288"))),
                    ("$M=4096$ (full bank)", HERE / SIM.format(n="N4194304"))):
        t = json.loads(f.read_text())["trajectories"]
        banks[name] = {a: t[a]["seeds"]["0"]["oracle"] for a in arms}

    end = {n: np.array([s[a][min(step[a], len(s[a]) - 1)] for a in arms]) for n, s in banks.items()}
    e512, e4096 = end.values()
    under = e512 - y < -0.10
    print(f"{under.sum()} verifiers whose M=512 endpoint is more than 0.10 below the measured accuracy: "
          f"M=4096 lowers it by {(e512 - e4096)[under].mean():.3f} on average")

    cells = [(n, "predicted accuracy", end[n], s[arms[0]][0]) for n, s in banks.items()]
    cells += [(n, "predicted accuracy\n(step 20)", np.array([s[a][20] for a in arms]), s[arms[0]][0])
              for n, s in banks.items()]
    lo, hi = min(c[2].min() for c in cells), max(c[2].max() for c in cells)
    xlim = (lo - 0.06 * (hi - lo), hi + 0.06 * (hi - lo))

    fig, axes = plt.subplots(1, 4, figsize=(5.5, 1.80))
    fig.subplots_adjust(left=0.058, right=0.982, bottom=0.235, top=0.790, wspace=0.30)
    for k, (ax, (name, xlabel, xs, t0)) in enumerate(zip(axes, cells)):
        rho, mse = panel(ax, xs, y, groups, t0, xlim, ylabel=(k == 0), xlabel=xlabel)
        ax.annotate(f"$\\rho$ {rho:+.3f}    MSE {mse:.3f}".replace("-", "−"), xy=(0.5, 1.0),
                    xycoords="axes fraction", xytext=(0, 2.0), textcoords="offset points",
                    ha="center", va="bottom", fontsize=5.4, color=INK)
        ax.set_title(name, fontsize=7.0, color=INK, pad=10.0)
        print(f"{name:24} {xlabel.replace(chr(10), ' '):30} rho {rho:+.3f}  MSE {mse:.3f}")

    out = HERE / "plots/bank_size_scatter"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(f"{out}.png", dpi=400)
    fig.savefig(f"{out}.pdf")
    print(f"-> {out}.pdf")


if __name__ == "__main__":
    main()
