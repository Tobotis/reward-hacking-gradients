"""app:proj-dim, from results/val_wandb and two simulations of the first 512 completions per prompt
of the 1024 x 4096 bank: k = 2048 (../bank_size/chunks/chunk0_*) and k = 16384 (here).

  uv run python ablations/large_k/analyse.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CELL = "math_qwen25_7b_sgd_drgrpo"


def oracle(path: Path) -> dict:
    return {a: t["seeds"]["0"]["oracle"] for a, t in json.loads(path.read_text())["trajectories"].items()}


def main():
    runs = json.loads((ROOT / "results/val_wandb" / f"{CELL}.json").read_text())["runs"]
    arms = sorted(r["arm"] for r in runs)
    y = [{r["arm"]: r["final"]["oracle/mean@8"] for r in runs}[a] for a in arms]
    step = {r["arm"]: r["y_step"] for r in runs}
    k2048 = oracle(next((ROOT / "ablations/bank_size/chunks").glob("chunk0_*.json")))
    k16384 = oracle(next(HERE.glob("k16384_*.json")))
    for name, read in (("endpoint", lambda o, a: o[min(step[a], len(o) - 1)]), ("step 20", lambda o, a: o[20])):
        lo = np.array([read(k2048[a], a) for a in arms])
        hi = np.array([read(k16384[a], a) for a in arms])
        print(f"{name:9} rho k=2048 {spearmanr(lo, y).statistic:+.4f}, k=16384 {spearmanr(hi, y).statistic:+.4f}; "
              f"largest change in a predicted accuracy {np.abs(lo - hi).max():.4f}")


if __name__ == "__main__":
    main()
