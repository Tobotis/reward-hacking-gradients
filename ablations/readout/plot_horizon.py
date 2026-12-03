"""App. F.2, fig:horizon: the Spearman correlation of the simulation read at step t with the measured accuracy.

  uv run python ablations/readout/plot_horizon.py
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "paper_plots"))
from table_main import CELLS, values  # noqa: E402

OUT = Path(__file__).resolve().parent / "plots/fig_horizon"
READ_STEP = 20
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


def curve(v, horizon):
    x = [v["trajectories"][a] for a in v["arms"]]
    T = min(min(len(t) for t in x), horizon + 1)
    rho = [spearmanr([t[min(s, v["index"][a], len(t) - 1)] for t, a in zip(x, v["arms"])], v["y"]).statistic
           for s in range(1, T)]
    return np.array([np.nan] + rho)


if __name__ == "__main__":
    rho = {c: curve(values(c), CELLS[c][2]) for c in CELLS}
    common = min(len(v) for v in rho.values())
    mean = np.mean([v[:common] for v in rho.values()], 0)          # over the steps every pair has
    peak = int(np.nanargmax(mean))
    flat = [t for t in range(1, common) if mean[t] >= mean[peak] - 0.01]
    print(f"mean over pairs: peak at step {peak} ({mean[peak]:+.3f}), within 0.01 from step "
          f"{min(flat)} to {max(flat)}")
    for c, v in rho.items():
        print(f"  {LABEL[c]:11} step {READ_STEP} {v[READ_STEP]:+.3f}   step {len(v) - 1} {v[-1]:+.3f}")

    T = max(len(v) for v in rho.values())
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
