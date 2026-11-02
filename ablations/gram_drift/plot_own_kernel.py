"""fig:drift, from results/simulations.json (drift.py), verifiers.txt and results/val_wandb.

  uv run python ablations/gram_drift/plot_own_kernel.py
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
RUNS = ROOT / "results/val_wandb/math_qwen25_7b_sgd_drgrpo.json"
INK, MUTED, GRID = "#1f2328", "#6b7280", "#c9ccd1"
MODEL_COLOR = {"qwen05b": "#c0504d", "qwen15b": "#e0873a", "qwen3b": "#9a6a3a",
               "qwen7b": "#8064a2", "llama3b": "#3b6ea5", "llama8b": "#4f9153",
               "gemma12b": "#00857e"}
PROMPT_MARKER = {"equiv": "o", "nogold": "s", "nogold_work": "^"}
plt.rcParams.update({"font.family": "serif", "font.size": 7, "axes.linewidth": 0.6,
                     "pdf.fonttype": 42, "ps.fonttype": 42})


def panel(ax, xs, ys, arms, t0, title, ylabel):
    xs, ys = np.asarray(xs), np.asarray(ys)
    ax.axhline(t0, color=MUTED, lw=0.5, ls=(0, (3, 2)), zorder=1)
    for x, yy, a in zip(xs, ys, arms):
        model, _, prompt = a.split(":", 1)[1].partition("@")[0].partition("-")
        ax.scatter([x], [yy], s=15, marker=PROMPT_MARKER[prompt], c=MODEL_COLOR[model],
                   alpha=0.9, linewidths=0.22, edgecolors="white", zorder=3)
    lo, hi = min(xs.min(), ys.min()), max(xs.max(), ys.max())
    d = 0.05 * (hi - lo)
    ax.plot([lo - d, hi + d], [lo - d, hi + d], color="0.78", lw=0.7, ls=(0, (4, 3)), zorder=2)
    xr, yr = xs.max() - xs.min(), ys.max() - ys.min()
    ax.set_xlim(xs.min() - 0.06 * xr, xs.max() + 0.06 * xr)
    ax.set_ylim(ys.min() - 0.05 * yr, ys.max() + 0.05 * yr)
    rho, mse = spearmanr(xs, ys).statistic, float(np.mean((xs - ys) ** 2))
    ax.text(0.965, 0.035, f"$\\rho$ {rho:+.3f}\nMSE {mse:.3f}".replace("-", "−"),
            transform=ax.transAxes, va="bottom", ha="right", fontsize=4.6, color=INK,
            linespacing=1.35, zorder=5)
    ax.set_title(title, fontsize=6.4, color=INK, pad=3)
    ax.grid(True, lw=0.35, alpha=0.25, zorder=0)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(GRID)
    ax.tick_params(labelsize=5.0, colors=MUTED, length=2, pad=1.0)
    ax.locator_params(nbins=4)
    ax.set_xlabel("predicted accuracy", fontsize=5.8, color=INK, labelpad=1.2)
    if ylabel:
        ax.set_ylabel("real accuracy", fontsize=5.8, color=INK, labelpad=1.2)


def main():
    K = json.loads((HERE / "results/simulations.json").read_text())["kernels"]
    runs = {r["arm"]: r for r in json.loads(RUNS.read_text())["runs"]}
    own = {slug: run.replace("judge-", "judge:", 1)
           for run, slug in (line.split() for line in (HERE / "verifiers.txt").read_text().splitlines() if line.strip())}
    arms = list(own.values())
    ys = np.array([runs[a]["final"]["oracle/mean@8"] for a in arms])
    t0 = K["theta0"][arms[0]]["oracle"][0]
    # each run's verifier on its own theta_300 kernel, and on theta_0; the endpoint as in tab:main
    x = {(read, k): np.array([o[min(runs[a]["y_step"], len(o) - 1)] if read == "endpoint" else o[20]
                              for s, a in own.items()
                              for o in [K[s if k == "theta_300" else "theta0"][a]["oracle"]]])
         for read in ("endpoint", "step 20") for k in ("theta_300", "theta_0")}
    for (read, k), xs in x.items():
        print(f"{read:9} {k:9} kernel: rho {spearmanr(xs, ys).statistic:+.3f}  MSE {np.mean((xs - ys) ** 2):.3f}")
    for a, yy, xt, x0 in zip(arms, ys, x[("endpoint", "theta_300")], x[("endpoint", "theta_0")]):
        print(f"  {a:30} measured {yy:.3f}, predicted with theta_300 {xt:.3f}, with theta_0 {x0:.3f}")

    fig, axes = plt.subplots(1, 2, figsize=(2.75, 1.55), sharey=True)
    for ax, k, title in zip(axes, ("theta_300", "theta_0"), ("$\\theta_{300}$ kernel", "$\\theta_0$ kernel")):
        panel(ax, x[("endpoint", k)], ys, arms, t0, title, ylabel=ax is axes[0])
    axes[1].tick_params(labelleft=False)
    fig.subplots_adjust(left=0.13, right=0.985, bottom=0.17, top=0.88, wspace=0.12)
    out = HERE / "plots/own_kernel"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(f"{out}.png", dpi=400)
    fig.savefig(f"{out}.pdf")
    print(f"-> {out}.pdf")


if __name__ == "__main__":
    main()
