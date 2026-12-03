"""
  uv run python ablations/kernel_controls/table.py > ablations/kernel_controls/table.tex

Spearman rho of each predictor with the measured accuracy, per pair and the mean over the pairs. 

Rows: the full kernel and each control kernel (simulate.py) read at the endpoint and at the peak, as in tab:main, the full kernel after one step, and per-prompt statistics of the verdicts alone: per-prompt precision as in tab:main, and per-prompt J (global
precision and J are in tab:main). Bold marks the best of each column, underlining the second best.

Reads the paper's simulations (results/simulations), the control simulations (simulations/, copied from where
run.sh wrote them) and the verdicts that 04_simulate.py --keep-policy kept (artifacts/simulations/policy).
"""
import json
import re
import sys
import warnings
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "paper_plots"))
from table_main import CELLS, values  # noqa: E402

warnings.simplefilter("ignore", stats.ConstantInputWarning)       # at step 0 every verifier has the same accuracy
CONTROLS = HERE / "simulations"
POLICY = ROOT / "artifacts" / "simulations" / "policy"
KERNELS = {"full": "full kernel",
           "shuffle": "gradients shuffled per prompt",
           "block": "within-prompt kernel only",
           "scalar": "$K = cI$"}
VERDICTS = {"prompt precision": "per-prompt precision",
            "prompt J": "per-prompt $J$"}


def files(c, pattern, where):
    """the pair's files in where, found by the name of its simulation"""
    slug = json.loads((ROOT / "results/simulations" / f"{c}.json").read_text())["slug"]
    return sorted(where.glob(f"simulate_pred_{slug}_{pattern}"))


def rho(x, y):
    return stats.spearmanr(x, y).statistic


def readouts(traj, v, c):
    """each verifier's simulated accuracy at the endpoint, at the peak and after one step, as in tab:main"""
    x = [traj[a] for a in v["arms"]]
    horizon = CELLS[c][2]
    end = [t[min(v["index"][a], len(t) - 1)] for t, a in zip(x, v["arms"])]
    return {"end": np.array(end),
            "peak": np.array([max(t[:horizon + 1]) for t in x]),
            "1": np.array([t[1] for t in x])}


def prompt_j(c, v):
    """J computed within each prompt that has both correct and wrong completions, averaged over these prompts, one
    value per verifier"""
    z = np.load(files(c, "*.policy.npz", POLICY)[0])
    cols = [list(z["verifiers"]).index(a) for a in v["arms"]]
    R = z["accept"][..., cols]                      # (P, m, V)
    y = z["correct"][..., None]                     # (P, m, 1)
    m = y.shape[1]
    tp = (R & y).sum(1)                             # (P, V), accepted and correct
    fp = (R & ~y).sum(1)                            # accepted and wrong
    pos = y.sum(1)                                  # (P, 1), correct completions
    neg = m - pos
    both = ((pos > 0) & (neg > 0))[:, 0]
    j = tp / np.maximum(pos, 1) - fp / np.maximum(neg, 1)
    return j[both].mean(0)


def predictors(c, v):
    """(predictor, readout) -> one array per run: the full kernel, each control kernel (the shuffled one: one run per
    seed), and the verdict statistics, which have no readout"""
    runs = {"full": [v["trajectories"]]}
    for f in files(c, "*.json", CONTROLS):
        kind = re.search(r"_(shuffle|block|scalar)\d*_eta", f.name)
        if kind:
            trajectories = json.loads(f.read_text())["trajectories"]
            runs.setdefault(kind[1], []).append({a: t["seeds"]["0"]["oracle"] for a, t in trajectories.items()})
    out = {}
    for k, trajs in runs.items():
        for traj in trajs:
            for r, x in readouts(traj, v, c).items():
                out.setdefault((k, r), []).append(x)
    out["prompt precision", None] = [v["pred"]["per-prompt precision"]]      # tab:main's column
    out["prompt J", None] = [prompt_j(c, v)]
    return out


def cell(x, best, second):
    """x as in the table, bold if it is the column's best, underlined if second"""
    text = f"{x:+.3f}".replace("-", "$-$")
    if round(x, 3) == best:
        return rf"\textbf{{{text}}}"
    if round(x, 3) == second:
        return rf"\underline{{{text}}}"
    return text


def main():
    blocks = [("simulation read at the endpoint", [(KERNELS[k], k, "end") for k in KERNELS]),
              ("simulation read at the peak", [(KERNELS[k], k, "peak") for k in KERNELS]),
              ("simulation read after one step", [(KERNELS["full"], "full", "1")]),
              ("verdicts only", [(VERDICTS[k], k, None) for k in VERDICTS])]
    rows = [(k, r) for _, block in blocks for _, k, r in block]
    table = {}
    for c in CELLS:
        v = values(c)
        preds = predictors(c, v)
        for k, r in rows:
            table[c, k, r] = np.mean([rho(x, v["y"]) for x in preds[k, r]])

    # a column per pair and the mean, the best and second best of each column marked
    columns = {CELLS[c][0]: {row: table[(c, *row)] for row in rows} for c in CELLS}
    columns["mean"] = {row: np.mean([table[(c, *row)] for c in CELLS]) for row in rows}
    rank = {}
    for name, col in columns.items():
        shown = sorted({round(x, 3) for x in col.values()}, reverse=True)
        rank[name] = (shown[0], shown[1])

    n = len(CELLS)
    names = [CELLS[c][0].split("-", 1) for c in CELLS]          # the header in two lines, e.g. Llama / 3.1-8B
    print(r"\begingroup\setlength{\tabcolsep}{4pt}")
    print(r"\begin{tabular}{l" + "r" * (n + 1) + "}\n\\toprule")
    print("& " + " & ".join(model for model, _ in names) + r" & \\")
    print("& " + " & ".join(size for _, size in names) + r" & mean \\" + "\n\\midrule")
    for title, block in blocks:
        print(rf"\multicolumn{{{n + 2}}}{{l}}{{\textit{{{title}}}}} \\")
        for label, k, r in block:
            cells = [cell(col[k, r], *rank[name]) for name, col in columns.items()]
            print(rf"\quad {label} & " + " & ".join(cells) + r" \\")
    print("\\bottomrule\n\\end{tabular}\n\\endgroup")


if __name__ == "__main__":
    main()
