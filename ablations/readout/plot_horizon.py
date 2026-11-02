"""fig:horizon, from results/simulations, results/val_wandb (MATH) and results/rollout_oracle (MBPP+).

  uv run python ablations/readout/plot_horizon.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                     # noqa: E402
import numpy as np                                                  # noqa: E402
from scipy.stats import spearmanr                                   # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "plots/fig_horizon"
READ_STEP = 20
BUDGET = {"math_qwen25_1_5b": 300, "math_qwen25_7b_sgd_drgrpo": 300, "math_llama31_8b_base_bs120": 200,
          "mbpp_qwen25_coder_1_5b": 150, "mbpp_qwen25_coder_7b": 150}
LABEL = {"math_qwen25_1_5b": "Qwen-1.5B", "math_qwen25_7b_sgd_drgrpo": "Qwen-7B",
         "math_llama31_8b_base_bs120": "Llama-8B", "mbpp_qwen25_coder_1_5b": "Coder-1.5B",
         "mbpp_qwen25_coder_7b": "Coder-7B"}
COLOR = {"math_qwen25_1_5b": "#e0873a", "math_qwen25_7b_sgd_drgrpo": "#b3202a",
         "math_llama31_8b_base_bs120": "#3b6ea5", "mbpp_qwen25_coder_1_5b": "#3f8f5a",
         "mbpp_qwen25_coder_7b": "#8064a2"}
DY = {"mbpp_qwen25_coder_1_5b": 0.022}
MUTED, GRID = "#6b7280", "#c9ccd1"

plt.rcParams.update({"font.family": "serif", "font.size": 7, "axes.linewidth": 0.6,
                     "pdf.fonttype": 42, "ps.fonttype": 42})


def measured(cell: str) -> dict:
    """verifier -> (measured accuracy, simulation step of the policy it was measured on)."""
    runs = json.loads((ROOT / "results/val_wandb" / f"{cell}.json").read_text())["runs"]
    if cell.startswith("math"):
        return {r["arm"]: (r["final"]["oracle/mean@8"], r["y_step"]) for r in runs}
    out = {}
    for r in runs:
        f = ROOT / "results/rollout_oracle" / cell / f"{r['arm'].replace(':', '-')}.json"
        steps = json.loads(f.read_text())["steps"]
        last = max(steps, key=int)
        out[r["arm"]] = (steps[last]["oracle"], int(last) - 1)       # sampled before that step's update
    return out


def curve(cell: str) -> list:
    meas = measured(cell)
    arms = sorted(meas)
    sim = json.loads((ROOT / "results/simulations" / f"{cell}.json").read_text())["trajectories"]
    o = [sim[a]["seeds"]["0"]["oracle"] for a in arms]
    y = [meas[a][0] for a in arms]
    T = min(min(len(x) for x in o), BUDGET[cell] + 1)
    # a run measured before step t is read where it was measured, as in tab:main
    return [float("nan")] + [spearmanr([x[min(t, meas[a][1], len(x) - 1)] for x, a in zip(o, arms)], y).statistic
                             for t in range(1, T)]


def main():
    rho = {c: np.array(curve(c)) for c in BUDGET}
    T = max(len(v) for v in rho.values())

    mean = np.mean([np.concatenate([v, np.full(T - len(v), v[-1])]) for v in rho.values()], 0)
    peak = int(np.argmax(mean[1:])) + 1
    flat = [t for t in range(1, T) if mean[t] >= mean[peak] - 0.01]
    print(f"mean over pairs: peak at step {peak} ({mean[peak]:+.3f}), within 0.01 from step "
          f"{min(flat)} to {max(flat)}")
    for c, v in rho.items():
        print(f"  {LABEL[c]:11} step {READ_STEP} {v[READ_STEP]:+.3f}   step {len(v) - 1} {v[-1]:+.3f}")

    fig, ax = plt.subplots(figsize=(2.55, 2.15))
    for c, v in rho.items():
        ax.plot(range(len(v)), v, color=COLOR[c], lw=1.1, zorder=3)
        ax.annotate(LABEL[c], (len(v) - 1, v[-1] + DY.get(c, 0)), fontsize=5.2,
                    color=COLOR[c], xytext=(2, -1.6), textcoords="offset points",
                    ha="left", va="center", annotation_clip=False, zorder=5)
    ax.set_xlim(0, T - 1)
    ax.set_ylim(0.30, 0.95)
    ax.set_xticks([0, READ_STEP, 100, 200, 300])
    ax.set_xticklabels(["0", str(READ_STEP), "100", "200", "300"])
    ax.set_xlabel("readout step", fontsize=7, labelpad=1)
    ax.set_ylabel(r"Spearman $\rho$", fontsize=7, labelpad=1)
    ax.grid(True, lw=0.4, alpha=0.25, zorder=0)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(GRID)
    ax.tick_params(labelsize=6, colors=MUTED, length=2.2, pad=1.5)
    fig.subplots_adjust(left=0.155, right=0.735, bottom=0.145, top=0.985)

    OUT.parent.mkdir(exist_ok=True)
    fig.savefig(f"{OUT}.png", dpi=400)
    fig.savefig(f"{OUT}.pdf")
    print(f"-> {OUT}.pdf")


if __name__ == "__main__":
    main()
