"""The bank-patching numbers (app:patch and the "Finite bank" paragraph), from results/val_wandb,
results/simulations and this folder's completions/ and simulations/.

  uv run python ablations/added_completions/analyse.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CELL = "math_qwen25_7b_sgd_drgrpo"


def main():
    runs = json.loads((ROOT / "results/val_wandb" / f"{CELL}.json").read_text())["runs"]
    arms = sorted(r["arm"] for r in runs)
    y = np.array([{r["arm"]: r["final"]["oracle/mean@8"] for r in runs}[a] for a in arms])
    step = {r["arm"]: r["y_step"] for r in runs}
    main_sim = json.loads((ROOT / "results/simulations" / f"{CELL}.json").read_text())
    sims = {a: json.loads((HERE / "simulations" / f"{a.replace(':', '-')}.json").read_text()) for a in arms}

    donor_step = {}
    for a in arms:
        for line in (HERE / "completions" / f"{a.replace(':', '-')}.jsonl").open():
            d = json.loads(line)
            donor_step.setdefault(d["prompt_idx"], set()).add(d["step"])
    steps = sorted(s for v in donor_step.values() for s in v)
    print(f"{len(donor_step)} donors per run, from steps {steps[0]}-{steps[-1]} (median "
          f"{steps[len(steps) // 2]}), the same in every run: {all(len(v) == 1 for v in donor_step.values())}")
    print(f"each patched bank replaces {len(donor_step)} of {main_sim['covered_rows']} completions; "
          f"initial accuracy unchanged: {all(s['patched']['oracle'][0] == s['baseline']['oracle'][0] for s in sims.values())}")

    for read, f in (("endpoint", lambda o, a: o[min(step[a], len(o) - 1)]), ("step 20", lambda o, a: o[20])):
        base = np.array([f(sims[a]["baseline"]["oracle"], a) for a in arms])
        patched = np.array([f(sims[a]["patched"]["oracle"], a) for a in arms])
        main = np.array([f(main_sim["trajectories"][a]["seeds"]["0"]["oracle"], a) for a in arms])
        assert np.abs(base - main).max() < 1e-4                      # the baseline is tab:main's simulation
        print(f"{read:9} rho {spearmanr(base, y).statistic:.3f} -> {spearmanr(patched, y).statistic:.3f}, "
              f"MSE {np.mean((base - y) ** 2):.3f} -> {np.mean((patched - y) ** 2):.3f}")
        if read == "endpoint":
            for name, k in (("over", base - y > 0.10), ("under", base - y < -0.10)):
                print(f"  {k.sum()} {name}-predicted by more than 0.10: mean absolute error "
                      f"{np.abs(base - y)[k].mean():.3f} -> {np.abs(patched - y)[k].mean():.3f}")


if __name__ == "__main__":
    main()
