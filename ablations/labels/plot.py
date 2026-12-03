"""
The figure of labels.py's table: rank correlation against the number of oracle labels, a panel per pair.
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                     # noqa: E402

from labels import BASELINES, DRAWS, NAMES, READOUTS, SHARES        # noqa: E402

HERE = Path(__file__).resolve().parent

COLORS = {"endpoint": "#8fbde3", "step 20": "#3f7fbf", "peak": "#14325c", "J": "#AA3377", "precision": "#b8a52e"}
MARKERS = {"endpoint": "o", "step 20": "s", "peak": "^", "J": "D", "precision": "v"}
ALPHA = {"endpoint": 0.3, "step 20": 0.15, "peak": 0.1, "J": 0.1, "precision": 0.15}
LABEL = {"endpoint": "simulation, endpoint", "step 20": "simulation, step 20", "peak": "simulation, peak",
         "J": "Youden's $J$, uniform labels", "precision": "precision, uniform labels"}
INK, MUTED, GRID = "#1f2328", "#6b7280", "#c9ccd1"


def table():
    """the rows labels.py wrote, numbers as floats"""
    with open(HERE / "table.csv") as f:
        rows = list(csv.DictReader(f))
    return [{k: v if k in ("pair", "readout") else float(v) for k, v in r.items()} for r in rows]


def style(ax, right):
    ax.set_xscale("log")
    ax.set_xticks([0.01, 0.1, 1, 10], ["0.01", "0.1", "1", "10"])
    ax.minorticks_off()
    ax.set_xlim(SHARES[0] / 1.4, right * 1.4)
    ax.grid(axis="y", lw=0.4, alpha=0.3, zorder=0)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(GRID)
    ax.tick_params(labelsize=6, colors=MUTED, length=2.2, pad=1.5)


def line(k):
    return dict(color=COLORS[k], lw=1.2, ls="-" if k in READOUTS else (0, (4, 1.5)), marker=MARKERS[k], ms=2.6,
                markeredgecolor="white", markeredgewidth=0.4)


def figure(rows):
    plt.rcParams.update({"font.family": "serif", "font.size": 7, "axes.linewidth": 0.6,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, axes = plt.subplots(2, 3, figsize=(5.5, 3.5), sharey=True)
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.12, top=0.93, wspace=0.12, hspace=0.42)
    axes = axes.ravel()
    right = max(r["bank"] / r["oracle_run"] for r in rows)
    for ax, pair in zip(axes, NAMES):
        style(ax, right)
        ax.axvline(1, color=MUTED, lw=0.6, ls=(0, (3, 2)), zorder=1)
        ax.set_title(NAMES[pair], fontsize=7, color=INK, pad=3)
        for k in READOUTS + BASELINES:
            curve = [r for r in rows if r["pair"] == pair and r["readout"] == k]
            if not curve:
                continue
            share = [r["share"] for r in curve]
            p5 = [r["p5"] for r in curve]
            p95 = [r["p95"] for r in curve]
            median = [r["median"] for r in curve]
            ax.fill_between(share, p5, p95, color=COLORS[k], alpha=ALPHA[k], lw=0, zorder=1)
            ax.plot(share, median, zorder=3, **line(k))
    for ax in axes[::3]:
        ax.set_ylabel(r"Spearman $\rho$", fontsize=7, color=INK, labelpad=2)
    axes[-1].axis("off")
    handles = [plt.Line2D([], [], label=LABEL[k], **line(k)) for k in READOUTS + BASELINES]
    handles += [plt.Rectangle((0, 0), 1, 1, color=MUTED, alpha=0.25, lw=0, label=f"5–95% of {DRAWS} label draws"),
                plt.Line2D([], [], color=MUTED, lw=0.6, ls=(0, (3, 2)), label="one oracle training run"),
                plt.Line2D([], [], ls="none", label="last point: all bank labels")]
    legend = axes[-1].legend(handles=handles, loc="center", fontsize=6, frameon=False, handlelength=2.2,
                             handletextpad=0.5, labelspacing=0.45)
    for t in legend.get_texts():
        t.set_color(INK)
    fig.supxlabel("oracle labels, in oracle training runs (log scale)", fontsize=7, color=INK, y=0.015)
    fig.savefig(HERE / "labels.pdf", metadata={"CreationDate": None})


if __name__ == "__main__":
    figure(table())                                 # after labels.py
