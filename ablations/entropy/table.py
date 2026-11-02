"""tab:entropy, from results/simulations and results/val_wandb.

  uv run python ablations/entropy/table.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
STEPS = (10, 20, 50, 100)
BUDGET = {"math_qwen25_1_5b": 300, "math_qwen25_7b_sgd_drgrpo": 300, "math_llama31_8b_base_bs120": 200,
          "mbpp_qwen25_coder_1_5b": 150, "mbpp_qwen25_coder_7b": 150}
ROW = {"math_qwen25_1_5b": "MATH  & Qwen2.5-1.5B      ", "math_qwen25_7b_sgd_drgrpo": "      & Qwen2.5-7B        ",
       "math_llama31_8b_base_bs120": "      & Llama-3.1-8B      ", "mbpp_qwen25_coder_1_5b": "MBPP+ & Qwen2.5-Coder-1.5B",
       "mbpp_qwen25_coder_7b": "      & Qwen2.5-Coder-7B  "}


def main():
    for cell, T in BUDGET.items():
        arms = [r["arm"] for r in json.loads((ROOT / "results/val_wandb" / f"{cell}.json").read_text())["runs"]]
        sim = json.loads((ROOT / "results/simulations" / f"{cell}.json").read_text())
        # effective completions per prompt: exp of the entropy over each prompt's m completions
        med = np.median(np.exp([sim["trajectories"][a]["seeds"]["0"]["ent"][:T + 1] for a in arms]), 0)
        print(f"{ROW[cell]} & {sim['bank_samples']} & " + " & ".join(f"{med[t]:.1f}" for t in STEPS)
              + f" & {med[-1]:.1f} \\\\")


if __name__ == "__main__":
    main()
