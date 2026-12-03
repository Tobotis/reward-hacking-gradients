"""App. F.8, tab:uncertainty: 
the mean over the five pairs of each readout's Spearman correlation minus each baseline's,
with 95% intervals from resampling whole judge models within each pair.
"""

import re
import sys
from pathlib import Path

import numpy as np
from scipy import stats
from tqdm import tqdm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "paper_plots"))
from table_main import CELLS, values  # noqa: E402

DRAWS = 4000
READOUTS = {"simulation (endpoint)": "endpoint", "simulation (step 20)": "step 20", "simulation (peak)": "peak"}
BASELINES = ["Youden's J", "precision", "accuracy", "per-prompt precision", "early RL"]
KEYS = [*READOUTS, *BASELINES]


def spearman(X, y):
    return np.array([stats.spearmanr(x, y).statistic for x in X])

# readout minus baseline, (pairs, readouts, baselines), measured and in every draw
rng = np.random.default_rng(1)
measured = np.zeros((len(CELLS), len(READOUTS), len(BASELINES)))
drawn = np.zeros((DRAWS, len(CELLS), len(READOUTS), len(BASELINES)))
for i, cell in enumerate(CELLS):
    v = values(cell)
    X = np.array([v["pred"][k] for k in KEYS], float)
    y = np.asarray(v["y"], float)
    models = np.array([re.match(r"judge:([a-z0-9]+)-", a)[1] for a in v["arms"]])      # each verifier's judge model
    members = [np.where(models == m)[0] for m in sorted(set(models))]

    rho = spearman(X, y)
    assert np.allclose(rho, [v["rho"][k] for k in KEYS]), f"{cell}: Spearman does not reproduce tab:main"
    measured[i] = rho[:len(READOUTS), None] - rho[None, len(READOUTS):]
    for d in tqdm(range(DRAWS), desc=CELLS[cell][0], unit="draw", leave=False):
        rows = np.concatenate([members[j] for j in rng.choice(len(members), len(members))])
        rho = spearman(X[:, rows], y[rows])
        drawn[d, i] = rho[:len(READOUTS), None] - rho[None, len(READOUTS):]
assert not np.isnan(drawn).any(), "a draw has a constant predictor or outcome"

mean = measured.mean(0)
lo, hi = np.percentile(drawn.mean(1), [2.5, 97.5], axis=0)

# draw table
lines = [r"\resizebox{\linewidth}{!}{%", r"\begin{tabular}{lrrrrr}", r"\toprule",
         r"readout minus & $J$ & precision & accuracy & prec$_{\prm}$ & early RL \\", r"\midrule"]
for r, name in enumerate(READOUTS.values()):
    cells = [f"${mean[r, b]:+.2f}$ {{\\scriptsize $[{lo[r, b]:.2f}, {hi[r, b]:.2f}]$}}" for b in range(len(BASELINES))]
    lines.append(f"{name} & " + " & ".join(cells) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}}"]
(HERE / "judge_bootstrap.tex").write_text("\n".join(lines) + "\n")
print("\n".join(lines))

print("\nintervals that exclude zero:")
for r, name in enumerate(READOUTS.values()):
    excluded = [b for k, b in enumerate(BASELINES) if lo[r, k] > 0 or hi[r, k] < 0]
    print(f"  {name}: {len(excluded)} of {len(BASELINES)} ({', '.join(excluded)})")
