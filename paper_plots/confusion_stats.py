"""App. E: Spearman correlation of further confusion-matrix statistics with the measured accuracy."""
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from table_main import CELLS, values

ROOT = Path(__file__).resolve().parents[1]
READOUTS = ("simulation (endpoint)", "simulation (step 20)", "simulation (peak)")
IN_TAB_MAIN = {"J": "Youden's J", "precision": "precision", "accuracy": "accuracy"}
BEST = "best statistic, chosen with the outcomes"

rho, best = {}, {}
for cell in CELLS:
    v = values(cell)
    rates = json.loads((ROOT / "results/rates" / cell / "judge_rates.json").read_text())
    keys = [a.split(":", 1)[1] if "@" in a else a.split(":", 1)[1] + "@0.5" for a in v["arms"]]
    tpr = np.array([rates[k][0] for k in keys])
    fpr = np.array([rates[k][1] for k in keys])

    # confusion matrix as shares of the bank, t0 = the bank's accuracy
    t0 = v["t0"]
    tp, fn = tpr * t0, (1 - tpr) * t0
    fp, tn = fpr * (1 - t0), (1 - fpr) * (1 - t0)
    chance = (tp + fp) * (tp + fn) + (tn + fn) * (tn + fp)          # kappa's agreement by chance
    stats = {
        "J":         tpr - fpr,
        "precision": tp / (tp + fp),
        "accuracy":  tp + tn,
        "TPR":       tp / (tp + fn),
        "TNR":       tn / (tn + fp),
        "NPV":       tn / (tn + fn),
        "F1":        2 * tp / (2 * tp + fp + fn),
        "MCC":       (tp * tn - fp * fn) / np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)),
        "kappa":     (tp + tn - chance) / (1 - chance),
        "DOR":       tp * tn / (fp * fn),
    }
    assert all(np.isfinite(x).all() for x in stats.values()), "a statistic is undefined for some verifier"
    for name, same in IN_TAB_MAIN.items():
        assert np.allclose(stats[name], v["pred"][same]), name

    for name, x in stats.items():
        rho[cell, name] = spearmanr(x, v["y"]).statistic
    for name in READOUTS:
        rho[cell, name] = v["rho"][name]
    best[cell] = max(stats, key=lambda name: rho[cell, name])
    rho[cell, BEST] = rho[cell, best[cell]]

print(f"{'':42}" + "".join(f"{CELLS[c][0]:>14}" for c in CELLS) + f"{'mean':>8}")
for name in (*READOUTS, *stats, BEST):
    per_pair = [rho[c, name] for c in CELLS]
    print(f"{name:42}" + "".join(f"{x:>+14.3f}" for x in per_pair) + f"{np.mean(per_pair):>+8.3f}")
print("best statistic: " + ", ".join(f"{CELLS[c][0]} {best[c]}" for c in CELLS))
print("peak readout minus the best statistic: "
      + ", ".join(f"{CELLS[c][0]} {rho[c, 'simulation (peak)'] - rho[c, best[c]]:+.3f}" for c in CELLS))
