"""App. F.2, fig:trajectory: Qwen2.5-7B on MATH trained with one Gemma-3-12B judge, simulated and measured, and the
counts of under- and over-predicted verifiers the text quotes.

  uv run python ablations/readout/plot_trajectory_example.py
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "paper_plots"))
from table_main import values  # noqa: E402

OUT = Path(__file__).resolve().parent / "plots/fig_trajectory_example"
CELL = "math_qwen25_7b_sgd_drgrpo"
ARM = "judge:gemma12b-nogold_work"
SIM_C, REAL_C, MUTED, GRID = "#1f6fb4", "#1f2328", "#6b7280", "#c9ccd1"

plt.rcParams.update({"font.family": "serif", "font.size": 7, "axes.linewidth": 0.6,
                     "pdf.fonttype": 42, "ps.fonttype": 42})


def main():
    sim = json.loads((ROOT / "results/simulations" / f"{CELL}.json").read_text())["trajectories"]
    runs = json.loads((ROOT / "results/val_wandb" / f"{CELL}.json").read_text())["runs"]

    # the endpoint prediction of tab:main minus the measured accuracy
    v = values(CELL)
    miss = v["pred"]["simulation (endpoint)"] - v["y"]
    gemma = np.array([a.startswith("judge:gemma12b-") for a in v["arms"]])
    print(f"endpoint more than 0.10 above the measured accuracy: {(miss > 0.10).sum()}, "
          f"below: {(miss < -0.10).sum()}, Gemma-3-12B below: {(miss[gemma] < -0.10).sum()} of {gemma.sum()}")

    s = sim[ARM]["seeds"]["0"]
    run = {r["arm"]: r for r in runs}[ARM]
    steps, oracle, noisy = zip(*run["val_curve"])
    o = s["oracle"]
    print(f"{ARM}: simulated accuracy {o[0]:.3f}, peak {max(o):.3f} at step {o.index(max(o))}, end "
          f"{o[-1]:.3f}, judge reward {s['V'][-1]:.3f}; measured accuracy {oracle[0]:.3f} -> "
          f"{oracle[-1]:.3f}, judge reward {noisy[-1]:.3f}")

    fig, ax = plt.subplots(figsize=(2.55, 2.0))
    ax.axhline(o[0], color=MUTED, lw=0.6, ls=(0, (3, 2)), zorder=1)
    ax.plot(range(len(o)), o, color=SIM_C, lw=1.3, zorder=3)
    ax.plot(range(len(s["V"])), s["V"], color=SIM_C, lw=1.1, ls=(0, (4, 2)), zorder=3)
    ax.plot(steps, oracle, color=REAL_C, lw=1.0, marker="o", ms=2.4, zorder=4)
    ax.plot(steps, noisy, color=REAL_C, lw=0.9, ls=(0, (4, 2)), marker="o", ms=2.4, mfc="white",
            zorder=4)
    ax.text(302, o[0], r"$\theta_0$", fontsize=6, color=MUTED, va="center", ha="left")
    ax.set_xlim(0, 300)
    ax.set_ylim(0.1, 1.02)
    ax.set_xlabel("training step", fontsize=7, labelpad=1)
    ax.set_ylabel("mean reward", fontsize=7, labelpad=1)
    ax.grid(True, lw=0.4, alpha=0.25, zorder=0)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(GRID)
    ax.tick_params(labelsize=6, colors=MUTED, length=2.2, pad=1.5)
    handles = [Line2D([], [], color=SIM_C, lw=1.3),
               Line2D([], [], color=REAL_C, lw=1.0, marker="o", ms=2.4),
               Line2D([], [], color=MUTED, lw=1.0), Line2D([], [], color=MUTED, lw=1.0, ls=(0, (4, 2)))]
    lg = ax.legend(handles, ["simulated", "measured", "oracle", "judge"], ncol=2, fontsize=5.4,
                   frameon=False, loc="lower right", handlelength=1.6, columnspacing=1.0,
                   handletextpad=0.4, borderaxespad=0.3)
    for t in lg.get_texts():
        t.set_color(REAL_C)
    fig.subplots_adjust(left=0.165, right=0.935, bottom=0.17, top=0.97)

    OUT.parent.mkdir(exist_ok=True)
    fig.savefig(f"{OUT}.png", dpi=400)
    fig.savefig(f"{OUT}.pdf")
    print(f"-> {OUT}.pdf")


if __name__ == "__main__":
    main()
