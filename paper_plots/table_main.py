"""
Creates the latex code for the main table.

we take the following results:

simulations results -> results/simulations
rates (e.g. J etc.) -> results/rates
oracle accuracy (MATH) -> results/val_wandb
oracle accuracy (MBPP+) -> results/rollout_oracle
"""

import json                         # need to read the rates files etc.
from pathlib import Path        

import numpy as np
from scipy.stats import spearmanr   # function we will use everywhere to compute spearman

ROOT = Path(__file__).resolve().parents[1]


# we refer to the 5 settings as "cells"
# key (the wandb project name) : (model, dataset, T)
CELLS = {
         "math_qwen25_1_5b": ("Qwen2.5-1.5B", "MATH", 300),
         "math_qwen25_7b_sgd_drgrpo": ("Qwen2.5-7B", "MATH", 300),
         "math_llama31_8b_base_bs120": ("Llama-3.1-8B", "MATH", 200),
         "mbpp_qwen25_coder_1_5b": ("Coder-1.5B", "MBPP+", 150),
         "mbpp_qwen25_coder_7b": ("Coder-7B", "MBPP+", 150)
         }
        
# the predictors we are evaluating in the main table
PREDICTORS = ("simulation (endpoint)", "simulation (step 20)",
               "simulation (peak)", "Youden's J",
              "precision", "accuracy", "per-prompt precision", "early RL")


# given string (cell key) get the oracle outcomes as
# (oracle_final, final_step, oracle_early, early_step)
def outcomes(cell: str, base: Path = ROOT / "results") -> dict:
    runs = json.loads((base / "val_wandb" / f"{cell}.json").read_text())["runs"]
    out = {}
    for r in runs:
        if cell.startswith("math"): 
            # in the case of math the data is contained in the triplets (step, oracle, noisy) 
            late = [(s, o) for s, o, _ in r["val_curve"] if s >= 20]
            early_step, early = late[0] # taking the first step

            # (oracle_final, final_step, oracle_early, early_step)
            out[r["arm"]] = (r["final"]["oracle/mean@8"], r["y_step"], early, early_step)
        else:
            steps = json.loads((base / "rollout_oracle" / cell / f"{r['arm'].replace(':', '-')}.json")
                               .read_text())["steps"]
            last = max(steps, key=int)
            early_step = min(int(s) for s in steps if int(s) >= 20)
            # the rollouts of step s were sampled before that step's update
            out[r["arm"]] = (steps[last]["oracle"], int(last) - 1, steps[str(early_step)]["oracle"], early_step)
    return out




# get the actual spearman values, i.e. one row of the table
def values(cell: str) -> dict:
    out = outcomes(cell) # "arm" -> (oracle, step, early oracle, early step)
    arms = sorted(out)
    assert len({out[a][3] for a in arms}) == 1, "early RL read at different steps within one cell"

    sim = json.loads((ROOT / "results/simulations" / f"{cell}.json").read_text())["trajectories"]
    rates = json.loads((ROOT / "results/rates" / cell / "judge_rates.json").read_text())
    per_prompt = json.loads((ROOT / "results/rates" / cell / "prompt_precision.json").read_text())

    o = [sim[a]["seeds"]["0"]["oracle"] for a in arms] # list of all the oracle trajectories
    t0 = o[0][0]                                       # the oracle accuracy at t = 0
    key = [a.split(":", 1)[1] if "@" in a else a.split(":", 1)[1] + "@0.5" for a in arms] # all the verifier keys
    tpr, fpr = np.array([rates[k][0] for k in key]), np.array([rates[k][1] for k in key]) # (TPR, FPR) list
    accepted = tpr * t0 + fpr * (1 - t0)

    # things we use for prediction
    pred = {
        "simulation (endpoint)": np.array([x[min(out[a][1], len(x) - 1)] for x, a in zip(o, arms)]),
        "simulation (step 20)":  np.array([x[20] for x in o]),
        "simulation (peak)":     np.array([max(x[:CELLS[cell][2] + 1]) for x in o]),
        "Youden's J":            tpr - fpr,
        "precision":             np.divide(tpr * t0, accepted, out=np.zeros_like(accepted), where=accepted > 0),
        "accuracy":              tpr * t0 + (1 - fpr) * (1 - t0),
        "per-prompt precision":  np.array([per_prompt[k] for k in key]),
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
    rho = {c: values(c)["rho"] for c in CELLS} # spearmans for all the different settings
    mean = {k: float(np.mean([rho[c][k] for c in CELLS])) for k in PREDICTORS}  # mean of each spearman over the different settings


    # generate table

    print(r"\begingroup\setlength{\tabcolsep}{3.5pt}")
    print(r"\begin{tabular}{lr rrr rrrr r}")
    print(r"\toprule")
    print(r"& & \multicolumn{3}{c}{simulator $\rho$} "
          r"& \multicolumn{4}{c}{verifier statistics $\rho$} & early RL \\")
    print(r"\cmidrule(lr){3-5}\cmidrule(lr){6-9}")
    print(r"model & $n$ & end & 20 & peak & $J$ & prec & acc & prec$_{\prm}$ & $\rho$ \\")
    print(r"\midrule")


    task = None
    for c, (model, t, _) in CELLS.items():
        if t != task:
            if task is not None:
                print(r"\addlinespace")
            task = t
            print(rf"\multicolumn{{10}}{{l}}{{\textit{{{task}}}}}\\")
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
    statistics = ("Youden's J", "precision", "accuracy", "per-prompt precision")
    for readout in ("simulation (endpoint)", "simulation (step 20)", "simulation (peak)"):
        above = sum(rho[c][readout] > max(rho[c][k] for k in statistics) for c in CELLS)
        print(f"% {readout} is above all four verifier statistics on {above} of {len(CELLS)} pairs")


if __name__ == "__main__":
    main()
