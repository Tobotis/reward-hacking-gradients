"""fig:bank-size, from results/val_wandb, results/simulations and this folder's simulations.

  uv run python ablations/bank_size/plot_bank_size.py
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                     # noqa: E402
import numpy as np                                                  # noqa: E402
from scipy.stats import spearmanr                                   # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CELL = "math_qwen25_7b_sgd_drgrpo"
BIG = "simulate_pred_qwen2_5_7b_math_tok4096_tmp1_tp1_ct0_pt65a959_bank1024x4096_N4194304_dr_grpo_gc1_eta0.1_vda2f70.json"
COLOR = {"endpoint": "#9dc3e0", "step 20": "#5b9bd1"}
INK, MUTED, GRID = "#1f2328", "#6b7280", "#c9ccd1"

plt.rcParams.update({"font.family": "serif", "font.size": 7, "axes.linewidth": 0.6,
                     "pdf.fonttype": 42, "ps.fonttype": 42})


def oracle(path: Path) -> dict:
    return {a: t["seeds"]["0"]["oracle"] for a, t in json.loads(path.read_text())["trajectories"].items()}


def draw(ax, rows, xlabel, first: bool):
    xs = np.arange(len(rows))
    for read, color in COLOR.items():
        mean = [r[read].mean() for r in rows]
        lo = [r[read].mean() - r[read].min() for r in rows]
        hi = [r[read].max() - r[read].mean() for r in rows]
        ax.errorbar(xs, mean, yerr=[lo, hi], color=color, lw=1.3, marker="o", ms=3.2,
                    capsize=2.0, elinewidth=0.8, markeredgecolor="white", markeredgewidth=0.4,
                    label=read if first else None, zorder=3)
    ax.set_xticks(xs)
    ax.set_xticklabels([r["label"] for r in rows])
    ax.set_xlim(-0.35, len(rows) - 0.65)
    ax.set_xlabel(xlabel, fontsize=7, color=INK, labelpad=2)
    ax.grid(axis="y", lw=0.4, alpha=0.3, zorder=0)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(GRID)
    ax.tick_params(labelsize=6, colors=MUTED, length=2.2, pad=1.5)
    if first:
        ax.set_ylabel(r"Spearman $\rho$", fontsize=7, color=INK, labelpad=2)
    else:
        ax.tick_params(labelleft=False)


def main():
    runs = json.loads((ROOT / "results/val_wandb" / f"{CELL}.json").read_text())["runs"]
    arms = sorted(r["arm"] for r in runs)
    y = [{r["arm"]: r["final"]["oracle/mean@8"] for r in runs}[a] for a in arms]
    step = {r["arm"]: r["y_step"] for r in runs}
    reads = {"endpoint": lambda o, a: o[min(step[a], len(o) - 1)], "step 20": lambda o, a: o[20],
             "peak": lambda o, a: max(o)}

    def row(label, sims):
        r = {k: np.array([spearmanr([f(s[a], a) for a in arms], y).statistic for s in sims])
             for k, f in reads.items()}
        print(f"{label:>8} {len(sims)} sim(s)  " + "  ".join(f"{k} {v.mean():+.3f}" for k, v in r.items()))
        return {"label": label.split("=")[1], **r}

    folds = {}
    for f in sorted((HERE / "folds").glob("*.json")):
        folds.setdefault(int(re.search(r"_p(\d+)m512f", f.name).group(1)), []).append(oracle(f))
    main_bank = oracle(ROOT / "results/simulations" / f"{CELL}.json")
    chunks = [oracle(f) for f in sorted((HERE / "chunks").glob("chunk*.json"))]
    prompts = [row(f"P={p}", folds[p]) for p in sorted(folds)] + [row("P=1024", [main_bank])]
    completions = [row("m=512", chunks), row("m=4096", [oracle(HERE / BIG)])]
    # the shape both sweeps share, P=1024 and M=512: the main bank against the 8 chunks
    print(f"P=1024, M=512, step 20: main bank {prompts[-1]['step 20'][0]:+.3f}, chunk 0 "
          f"{completions[0]['step 20'][0]:+.3f}, sd over the chunks {completions[0]['step 20'].std(ddof=1):.3f}")

    fig, axes = plt.subplots(1, 2, figsize=(4.9, 2.10), sharey=True,
                             gridspec_kw={"width_ratios": [2.0, 1.0]})
    draw(axes[0], prompts, "prompts $P$   ($M = 512$)", True)
    draw(axes[1], completions, "completions $M$   ($P = 1024$)", False)
    axes[0].set_ylim(-0.15, 1.0)
    lg = axes[0].legend(fontsize=6, frameon=False, loc="lower right", handlelength=1.4,
                        handletextpad=0.4, labelspacing=0.3, borderpad=0.2)
    for t in lg.get_texts():
        t.set_color(INK)
    fig.subplots_adjust(left=0.105, right=0.978, bottom=0.185, top=0.97, wspace=0.07)

    out = HERE / "plots/bank_size"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(f"{out}.png", dpi=400)
    fig.savefig(f"{out}.pdf")
    print(f"-> {out}.pdf")


if __name__ == "__main__":
    main()
