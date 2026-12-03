"""App. F.9, fig:cost, from cost.py's tables.

  uv run python ablations/cost/plot_cost.py      
"""
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

HERE = Path(__file__).resolve().parent
POOL = 126
TITLE = {"math_qwen25_7b_sgd_drgrpo": "Qwen2.5-7B, MATH", "math_qwen25_1_5b": "Qwen2.5-1.5B, MATH",
         "math_llama31_8b_base_bs120": "Llama-3.1-8B, MATH", "mbpp_qwen25_coder_1_5b": "Coder-1.5B, MBPP+",
         "mbpp_qwen25_coder_7b": "Coder-7B, MBPP+"}
INK, MUTED, GRID = "#1f2328", "#6b7280", "#c9ccd1"
STYLE = {"simulation, endpoint": dict(color="#8fbde3", marker="o", ms=3.0, lw=1.3, zorder=6),
         "simulation, step 20": dict(color="#3f7fbf", marker="s", ms=3.0, lw=1.3, zorder=6),
         "simulation, peak": dict(color="#14325c", marker="^", ms=3.2, lw=1.3, zorder=5),
         "J": dict(color="#AA3377", marker="D", ms=2.6, lw=1.0, zorder=4),
         "precision": dict(color="#b8a52e", marker="v", ms=3.0, lw=1.0, zorder=4),
         "early RL": dict(color="#228833", marker="o", ms=2.4, lw=1.0, zorder=3)}
LABEL = {"J": "Youden's $J$", "early RL": "RL, all verifiers trained to step $t$"}
RUN_LINE = dict(color=MUTED, lw=0.8, ls=(0, (3, 2)), zorder=2)

points = defaultdict(list)
for p in csv.DictReader(open(HERE / "pareto.csv")):
    points[p["pair"]].append({k: float(p[k]) if k in ("gpu_h", "rho", "sd") else p[k] for k in p})
stages = {r["pair"]: r for r in csv.DictReader(open(HERE / "cost_by_stage.csv"))}

plt.rcParams.update({"font.family": "serif", "font.size": 7, "axes.linewidth": 0.6, "pdf.fonttype": 42, "ps.fonttype": 42})
fig, axes = plt.subplots(2, 3, figsize=(5.5, 3.5), sharey=True)
fig.subplots_adjust(left=0.075, right=0.985, bottom=0.12, top=0.93, wspace=0.12, hspace=0.42)
axes = axes.ravel()
for ax, (pair, pts) in zip(axes, points.items()):
    for name, style in STYLE.items():
        q = sorted((p for p in pts if p["method"] == name), key=lambda p: p["gpu_h"])
        x, m, e = (np.array([p[k] for p in q]) for k in ("gpu_h", "rho", "sd"))
        if e.any():
            ax.errorbar(x, m, yerr=np.where(e > 0, e, np.nan), capsize=1.3, elinewidth=0.6, markeredgewidth=0.4,
                        markeredgecolor="white", **style)
        else:
            ax.plot(x, m, markeredgecolor="white", markeredgewidth=0.4, **style)
    ax.axvline(float(stages[pair]["one_training_run"]), **RUN_LINE)
    ax.set_xscale("log")
    ax.set_xlim(0.05, 6000)
    ax.set_xticks([0.1, 1, 10, 100, 1000], ["0.1", "1", "10", "100", "1000"])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_title(f"{TITLE[pair]} ({stages[pair]['gpu']})", fontsize=7, color=INK, pad=3)
    if stages[pair]["training_gpu"] != stages[pair]["gpu"]:          # the paper's runs of this pair used other GPUs
        ax.text(0.97, 0.04, "RL on\n" + stages[pair]["training_gpu"], transform=ax.transAxes, ha="right", va="bottom",
                fontsize=5.5, color=MUTED)
    ax.grid(lw=0.4, alpha=0.3, zorder=1)
    ax.set_axisbelow(False)
    ax.axhline(0, color=GRID, lw=0.6, zorder=1)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(labelsize=6, colors=MUTED, length=2.2, pad=1.5)
for ax in axes[::3]:
    ax.set_ylabel(r"Spearman $\rho$", fontsize=7, color=INK, labelpad=2)
axes[0].set_ylim(-0.25, 1.03)
fig.supxlabel(f"GPU-hours for a pool of {POOL} verifiers (log scale)", fontsize=7, color=INK, y=0.015)
handles = [plt.Line2D([], [], **{k: v for k, v in style.items() if k != "zorder"}, label=LABEL.get(n, n))
           for n, style in STYLE.items()]
handles.append(plt.Line2D([], [], **{k: v for k, v in RUN_LINE.items() if k != "zorder"}, label="one training run"))
axes[-1].axis("off")
legend = axes[-1].legend(handles=handles, loc="center", fontsize=6, frameon=False, handlelength=2.2,
                         handletextpad=0.5, labelspacing=0.45)
for t in legend.get_texts():
    t.set_color(INK)
fig.savefig(HERE / "pareto.pdf", metadata={"CreationDate": None})
