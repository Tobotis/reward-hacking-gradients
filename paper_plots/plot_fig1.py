"""Figure 1: fig1a_youden.pdf and fig1b_teaser.pdf, from the numbers of table_main.py.

  uv run python paper_plots/plot_fig1.py
"""
from __future__ import annotations

import itertools
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                     # noqa: E402

from table_main import CELLS, values                                # noqa: E402

HERE = Path(__file__).resolve().parent
HEIGHT = 2.25
SEVEN = "math_qwen25_7b_sgd_drgrpo"
INK, MUTED = "#1f2328", "#6b7280"
BARS = {"simulation (endpoint)": ("gradient-based sim (endpoint)", "#9dc3e0"),
        "simulation (step 20)": ("gradient-based sim (step 20)", "#5b9bd1"),
        "Youden's J": ("Youden's $J$", "#AA3377"),
        "precision": ("precision", "#CCBB44")}
SHORT = {"math_qwen25_1_5b": "Qwen2.5\n1.5B", "math_qwen25_7b_sgd_drgrpo": "Qwen2.5\n7B",
         "math_llama31_8b_base_bs120": "Llama-3.1\n8B", "mbpp_qwen25_coder_1_5b": "Coder\n1.5B",
         "mbpp_qwen25_coder_7b": "Coder\n7B"}
MODEL_COLOR = {"qwen05b": "#c0504d", "qwen15b": "#e0873a", "qwen3b": "#9a6a3a",
               "qwen7b": "#8064a2", "llama3b": "#3b6ea5", "llama8b": "#4f9153",
               "gemma12b": "#00857e"}
PROMPT_MARKER = {"equiv": "o", "nogold": "s", "nogold_work": "^"}

plt.rcParams.update({"font.family": "serif", "font.size": 7, "axes.linewidth": 0.6,
                     "pdf.fonttype": 42, "ps.fonttype": 42})


def fig1b():
    cells = list(CELLS)
    R = {c: values(c) for c in cells}
    fig, ax = plt.subplots(figsize=(3.4, HEIGHT))
    w, xs = 0.80 / len(BARS), range(len(cells))
    for i, (key, (label, color)) in enumerate(BARS.items()):
        ax.bar([x + (i - (len(BARS) - 1) / 2) * w for x in xs], [R[c]["rho"][key] for c in cells], w,
               color=color, label=label, zorder=3, edgecolor="white", lw=0.4)
        print(f"{label:30} " + "  ".join(f"{R[c]['rho'][key]:+.3f}" for c in cells))
    ax.axhline(0, color=MUTED, lw=0.7, zorder=4)
    ax.set_xticks(list(xs))
    ax.set_xticklabels([f"{SHORT[c]}\n$n$={R[c]['n']}" for c in cells], fontsize=5.8)
    ax.set_xlim(-0.55, len(cells) - 0.45)
    ax.set_ylim(-0.30, 1.06)
    ax.set_ylabel("Spearman $\\rho$", fontsize=7)
    ax.grid(axis="y", alpha=.3, lw=.4, zorder=0)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(axis="y", labelsize=6, length=2)
    ax.tick_params(axis="x", length=0, pad=2)
    ax.axvline(2.5, color="#c9ccd1", lw=0.6, ls=(0, (3, 2)), zorder=1)
    ax.text(1.0, 0.99, "MATH", fontsize=5.8, ha="center", color=MUTED)
    ax.text(3.5, 0.99, "MBPP+", fontsize=5.8, ha="center", color=MUTED)
    lg = ax.legend(fontsize=5.6, frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0),
                   handlelength=0.9, handletextpad=0.35, columnspacing=1.4, labelspacing=0.35,
                   borderpad=0.1)
    fig.tight_layout()
    # grow the axes until the legend's top sits 3pt below the top of the canvas
    fig.canvas.draw()
    legend_top = lg.get_window_extent().transformed(fig.transFigure.inverted()).y1
    pos = ax.get_position()
    ax.set_position([pos.x0, pos.y0, pos.width, pos.height + (1 - 3 / 72 / HEIGHT) - legend_top])
    fig.text(0.012, 0.99, "(b)", fontsize=9, fontweight="bold", va="top", ha="left")
    for ext in ("pdf", "png"):
        fig.savefig(HERE / f"fig1b_teaser.{ext}", dpi=300)
    y0, y1 = ax.get_position().y0, ax.get_position().y1
    plt.close(fig)
    return y0, y1


def base_label(fig, ax, t0, x, y):
    # at the first end of the base line, above it or below it, where the label covers no point
    r = fig.canvas.get_renderer()
    to_data = ax.transData.inverted()
    pad = 3.0 * fig.dpi / 72
    for xa, dx, ha, dy, va in ((1.0, -1, "right", 1.5, "bottom"), (0.0, 1, "left", 1.5, "bottom"),
                               (1.0, -1, "right", -1.5, "top"), (0.0, 1, "left", -1.5, "top")):
        t = ax.annotate("base", xy=(xa, t0), xycoords=("axes fraction", "data"), xytext=(dx, dy),
                        textcoords="offset points", ha=ha, va=va, fontsize=6.0, color=MUTED)
        fig.canvas.draw()
        (x0, y0), (x1, y1) = to_data.transform(t.get_window_extent(r).padded(pad).get_points())
        if not ((x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)).any():
            return
        t.remove()
    raise SystemExit("neither end of the base line is free for its label")


def fig1a(by0: float, by1: float):
    v = values(SEVEN)
    x, y, t0, rho = v["pred"]["Youden's J"], v["y"], v["t0"], v["rho"]["Youden's J"]
    groups = [tuple(a.split(":", 1)[1].partition("@")[0].split("-", 1)) for a in v["arms"]]

    fig = plt.figure(figsize=(2.61, HEIGHT))
    ax = fig.add_axes([0.2, 0.1, 0.7, 0.6])
    ax.axhline(t0, color=MUTED, lw=0.6, ls=(0, (3, 2)), zorder=1)
    for model, color in MODEL_COLOR.items():
        for prompt, marker in PROMPT_MARKER.items():
            idx = [i for i, g in enumerate(groups) if g == (model, prompt)]
            if idx:
                ax.scatter(x[idx], y[idx], s=34, marker=marker, c=color, alpha=0.9,
                           linewidths=0.3, edgecolors="white", zorder=3)
    ax.set_xlim(x.min() - 0.05 * (x.max() - x.min()), x.max() + 0.05 * (x.max() - x.min()))
    ax.set_ylim(y.min() - 0.05 * (y.max() - y.min()), y.max() + 0.05 * (y.max() - y.min()))
    ax.set_xlabel("Youden's $J = \\mathrm{TPR} - \\mathrm{FPR}$", fontsize=7, color=INK, labelpad=2)
    ax.set_ylabel("accuracy after training\nwith the judge", fontsize=7, color=INK, labelpad=2)
    ax.grid(alpha=.25, lw=.4, zorder=0)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(labelsize=6, length=2.5)
    ax.locator_params(nbins=5)
    fig.text(0.012, 0.99, "(a)", fontsize=9, fontweight="bold", va="top", ha="left")

    # the axes span the height of panel (b)'s axes and are centred with their labels
    W, H = fig.get_size_inches()
    fig.canvas.draw()
    pos = ax.get_position()
    tight = ax.get_tightbbox(fig.canvas.get_renderer()).transformed(fig.transFigure.inverted())
    left_of = pos.x0 - tight.x0
    width = (1 - 2 * 3.0 / 72 / W - left_of) * W
    block = left_of + width / W
    ax.set_position([(1 - block) / 2 + left_of, by0, width / W, by1 - by0])
    fig.canvas.draw()
    base_label(fig, ax, t0, x, y)

    # the two judges whose J agree within 0.02 and whose outcomes differ most
    gap, i, j = max((abs(y[i] - y[j]), i, j) for i, j in itertools.combinations(range(len(x)), 2)
                    if abs(x[i] - x[j]) <= 0.02)
    xm = (x[i] + x[j]) / 2
    ax.plot([xm, xm], [min(y[i], y[j]), max(y[i], y[j])], color=INK, lw=0.8, zorder=2.5, ls=(0, (3, 2)))
    for k, name, dy, va in zip((j, i) if y[j] > y[i] else (i, j), "AB", (4, 0), ("bottom", "center")):
        ax.scatter(x[k], y[k], s=80, facecolors="none", edgecolors=INK, linewidths=0.7, zorder=4)
        ax.annotate(name, (x[k], y[k]), xytext=(-4 if dy else -6, dy), textcoords="offset points",
                    ha="right", va=va, fontsize=6.5, fontweight="bold", color=INK, zorder=5)
    ax.annotate("$J_A \\approx J_B$, but different\ntraining outcomes", (xm, 0.09), xytext=(4, 0),
                textcoords="offset points", ha="left", va="center", fontsize=5.5, color=INK,
                linespacing=1.2)
    ax.annotate(f"Spearman $\\rho$ = {rho:.3f}".replace("-", "−"), xy=(0.5, 1.0),
                xycoords="axes fraction", xytext=(0, 4), textcoords="offset points",
                ha="center", va="bottom", fontsize=7, color=INK)
    for ext in ("pdf", "png"):
        fig.savefig(HERE / f"fig1a_youden.{ext}", dpi=300)
    plt.close(fig)
    print(f"Youden's J on Qwen2.5-7B: rho {rho:.3f}; A = {v['arms'][j if y[j] > y[i] else i]}, "
          f"B = {v['arms'][i if y[j] > y[i] else j]}: J {x[i]:.3f} / {x[j]:.3f}, accuracy gap {gap:.3f}")


if __name__ == "__main__":
    fig1a(*fig1b())
