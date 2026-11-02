"""tab:main, from results/simulations, results/rates, results/val_wandb (MATH) and
results/rollout_oracle (MBPP+). The figure scripts read the same numbers through values().

  uv run python paper_plots/table_main.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
CELLS = {"math_qwen25_1_5b": ("Qwen2.5-1.5B", "MATH", 300),
         "math_qwen25_7b_sgd_drgrpo": ("Qwen2.5-7B", "MATH", 300),
         "math_llama31_8b_base_bs120": ("Llama-3.1-8B", "MATH", 200),
         "mbpp_qwen25_coder_1_5b": ("Coder-1.5B", "MBPP+", 150),
         "mbpp_qwen25_coder_7b": ("Coder-7B", "MBPP+", 150)}
PREDICTORS = ("simulation (endpoint)", "simulation (step 20)", "simulation (peak)", "Youden's J",
              "precision", "accuracy", "early RL")


def outcomes(cell: str, base: Path = ROOT / "results") -> dict:
    """verifier -> measured accuracy, the simulation step it was measured at, and early RL."""
    runs = json.loads((base / "val_wandb" / f"{cell}.json").read_text())["runs"]
    out = {}
    for r in runs:
        if cell.startswith("math"):
            early_step, early = next((s, o) for s, o, _ in r["val_curve"] if s >= 20)
            out[r["arm"]] = (r["final"]["oracle/mean@8"], r["y_step"], early, early_step)
        else:
            steps = json.loads((base / "rollout_oracle" / cell / f"{r['arm'].replace(':', '-')}.json")
                               .read_text())["steps"]
            last = max(steps, key=int)
            early_step = min(int(s) for s in steps if int(s) >= 20)
            # the rollouts of step s were sampled before that step's update
            out[r["arm"]] = (steps[last]["oracle"], int(last) - 1, steps[str(early_step)]["oracle"], early_step)
    return out


def values(cell: str) -> dict:
    out = outcomes(cell)
    arms = sorted(out)
    assert len({out[a][3] for a in arms}) == 1, "early RL read at different steps"
    sim = json.loads((ROOT / "results/simulations" / f"{cell}.json").read_text())["trajectories"]
    rates = json.loads((ROOT / "results/rates" / cell / "judge_rates.json").read_text())
    o = [sim[a]["seeds"]["0"]["oracle"] for a in arms]
    t0 = o[0][0]
    key = [a.split(":", 1)[1] if "@" in a else a.split(":", 1)[1] + "@0.5" for a in arms]
    tpr, fpr = np.array([rates[k][0] for k in key]), np.array([rates[k][1] for k in key])
    accepted = tpr * t0 + fpr * (1 - t0)
    pred = {
        "simulation (endpoint)": np.array([x[min(out[a][1], len(x) - 1)] for x, a in zip(o, arms)]),
        "simulation (step 20)": np.array([x[20] for x in o]),
        "simulation (peak)": np.array([max(x[:CELLS[cell][2] + 1]) for x in o]),
        "Youden's J": tpr - fpr,
        "precision": np.divide(tpr * t0, accepted, out=np.zeros_like(accepted), where=accepted > 0),
        "accuracy": tpr * t0 + (1 - fpr) * (1 - t0),
        "early RL": np.array([out[a][2] for a in arms]),
    }
    y = np.array([out[a][0] for a in arms])
    return dict(arms=arms, n=len(arms), y=y, t0=t0, pred=pred, trajectories=dict(zip(arms, o)),
                index={a: out[a][1] for a in arms},
                rho={k: float(spearmanr(v, y).statistic) for k, v in pred.items()})


def num(v: float, best: float) -> str:
    t = f"{v:+.3f}"
    t = f"$-${t[1:]}" if t.startswith("-") else t
    return rf"\textbf{{{t}}}" if abs(v - best) <= 1e-12 else t


def main():
    rho = {c: values(c)["rho"] for c in CELLS}
    mean = {k: float(np.mean([rho[c][k] for c in CELLS])) for k in PREDICTORS}
    print(r"\begingroup\setlength{\tabcolsep}{4pt}")
    print(r"\begin{tabular}{lr rrr rrr r}")
    print(r"\toprule")
    print(r"& & \multicolumn{3}{c}{simulator $\rho$} "
          r"& \multicolumn{3}{c}{verifier statistics $\rho$} & early RL \\")
    print(r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}")
    print(r"model & $n$ & end & 20 & peak & $J$ & prec & acc & $\rho$ \\")
    print(r"\midrule")
    task = None
    for c, (model, t, _) in CELLS.items():
        if t != task:
            if task is not None:
                print(r"\addlinespace")
            task = t
            print(rf"\multicolumn{{9}}{{l}}{{\textit{{{task}}}}}\\")
        best = max(rho[c].values())
        n = len(outcomes(c))
        print(rf"\quad {model} & {n} & " + " & ".join(num(rho[c][k], best) for k in PREDICTORS) + r" \\")
    print(r"\midrule")
    print(r"mean & & " + " & ".join(num(mean[k], max(mean.values())) for k in PREDICTORS) + r" \\")
    print(r"\bottomrule")
    print(r"\end{tabular}")
    print(r"\endgroup")
    beats = sum(rho[c]["simulation (endpoint)"] > max(rho[c]["Youden's J"], rho[c]["precision"]) for c in CELLS)
    print(f"% the endpoint beats both J and precision on {beats} of {len(CELLS)} pairs")


if __name__ == "__main__":
    main()
