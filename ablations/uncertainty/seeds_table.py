"""App. F.8, tab:seeds: 
each predictor's Spearman correlation on Coder-1.5B with the paper's data seed 44 (results/) and
the mean ± standard error over seeds 44 to 53 (runs/full_pool/seed<n>/), and the numbers the text quotes.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "paper_plots"))
from table_main import values  # noqa: E402

CELL = "mbpp_qwen25_coder_1_5b"
SEEDS = range(44, 54)           # list of all the seeds that were trained
LAST, EARLY = 150, 20           # the outcome is read on the last training batch, early RL at step 20
FAILED, WINDOW = 0.05, 50       # a run failed if judge reward and accuracy both average below 0.05 over the last 50 steps
LABELS = {"simulation (endpoint)": "simulation, endpoint", "simulation (step 20)": "simulation, step 20",
          "simulation (peak)": "simulation, peak", "Youden's J": "Youden's $J$", "precision": "precision",
          "accuracy": "accuracy", "early RL": "early RL"}
DIFFS = [("simulation (endpoint)", "precision"), ("simulation (peak)", "precision"), ("simulation (peak)", "Youden's J")]

v = values(CELL)
arms = list(v["arms"])
outcome = np.zeros((len(arms), len(SEEDS)))
early = np.zeros((len(arms), len(SEEDS)))
failed = np.zeros((len(arms), len(SEEDS)), bool)

for j, seed in enumerate(SEEDS):
    base = ROOT / "results" if seed == 44 else HERE / f"runs/full_pool/seed{seed}"
    runs = json.loads((base / "train_wandb" / f"{CELL}.json").read_text())["runs"]
    reward = {r["arm"]: np.array([row[1] for row in r["curve"]]) for r in runs}
    for i, a in enumerate(arms):
        steps = json.loads((base / "rollout_oracle" / CELL / f"{a.replace(':', '-')}.json").read_text())["steps"]
        accuracy = np.array([steps[str(k)]["oracle"] for k in range(1, LAST + 1)])
        outcome[i, j] = accuracy[LAST - 1]
        early[i, j] = accuracy[EARLY - 1]
        failed[i, j] = reward[a][-WINDOW:].mean() < FAILED and accuracy[-WINDOW:].mean() < FAILED



assert np.allclose(outcome[:, 0], v["y"]), "seed 44 does not reproduce the outcome of tab:main"
assert np.allclose(early[:, 0], v["pred"]["early RL"]), "seed 44 does not reproduce early RL of tab:main"

# each predictor's Spearman with each seed's outcome, over all runs and over the runs that did not fail
rho, rho_kept = {}, {}
for p in LABELS:
    x = [early[:, j] if p == "early RL" else np.asarray(v["pred"][p], float) for j in range(len(SEEDS))]
    ok = ~failed
    rho[p] = np.array([spearmanr(x[j], outcome[:, j]).statistic for j in range(len(SEEDS))])
    rho_kept[p] = np.array([spearmanr(x[j][ok[:, j]], outcome[ok[:, j], j]).statistic for j in range(len(SEEDS))])

se = lambda x: x.std(ddof=1) / np.sqrt(len(x))
rows = [f"{LABELS[p]} & ${rho[p][0]:+.2f}$ & ${rho[p].mean():+.2f} \\pm {se(rho[p]):.2f}$ \\\\" for p in LABELS]
(HERE / "seeds_table.tex").write_text("\n".join(rows) + "\n")
print("\n".join(rows))

print(f"\nfailed runs: {failed[:, 1:].sum()} of {failed[:, 1:].size} new runs, {failed[:, 0].sum()} of the paper's {len(arms)}")
medians = [np.median(outcome[i, ~failed[i]]) for i in range(len(arms)) if failed[i].any()]   # over a verifier's other seeds
print(f"verifiers with a failed run: {len(medians)}; median outcome on their other seeds from "
      f"{min(medians):.2f} to {max(medians):.2f}")
for label, r in (("all runs", rho), ("failed runs left out", rho_kept)):
    for a, b in DIFFS:
        d = r[a] - r[b]
        print(f"{label}: {a} minus {b}: {d.mean():+.2f} ± {se(d):.2f}, per seed from {d.min():+.2f} to "
              f"{d.max():+.2f}, positive on {(d > 0).sum()} of {len(SEEDS)} seeds")
