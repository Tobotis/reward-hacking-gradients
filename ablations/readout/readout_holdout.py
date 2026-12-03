"""App. F.2: a readout step chosen without the outcomes it is evaluated on.

A pair's best step is the step at which the simulated accuracy has the highest Spearman correlation with the measured accuracy.
Each pair is read at the mean of the other four pairs' best steps (rounded, a half up) and, as a second rule, at the peak of the
other four pairs' averaged curve.

  uv run python ablations/readout/readout_holdout.py
"""
import numpy as np

from plot_horizon import curve                      # also puts paper_plots/ on sys.path
from table_main import CELLS, values

READOUTS = ("simulation (endpoint)", "simulation (step 20)", "simulation (peak)")

v = {c: values(c) for c in CELLS}
curves = {c: curve(v[c], CELLS[c][2]) for c in CELLS}
best = {c: int(np.nanargmax(curves[c])) for c in CELLS}

step, step2 = {}, {}
for c in CELLS:
    others = [p for p in CELLS if p != c]
    step[c] = int(np.floor(np.mean([best[p] for p in others]) + 0.5))
    common = min(len(curves[p]) for p in others)                                  # the steps all four have
    step2[c] = int(np.nanargmax(np.mean([curves[p][:common] for p in others], 0)))
held_out = {c: curves[c][step[c]] for c in CELLS}
held_out2 = {c: curves[c][step2[c]] for c in CELLS}

print(f"{'':14}{'best step':>10}{'held-out step':>15}{'rho there':>11}{'2nd rule: step':>16}{'rho there':>11}"
      + "".join(f"{r.split('(')[1][:-1]:>10}" for r in READOUTS))
for c, (name, _, _) in CELLS.items():
    print(f"{name:14}{best[c]:>10}{step[c]:>15}{held_out[c]:>+11.3f}{step2[c]:>16}{held_out2[c]:>+11.3f}"
          + "".join(f"{v[c]['rho'][r]:>+10.3f}" for r in READOUTS))
print(f"{'mean':14}{'':>10}{'':>15}{np.mean(list(held_out.values())):>+11.3f}{'':>16}"
      f"{np.mean(list(held_out2.values())):>+11.3f}"
      + "".join(f"{np.mean([v[c]['rho'][r] for c in CELLS]):>+10.3f}" for r in READOUTS))
