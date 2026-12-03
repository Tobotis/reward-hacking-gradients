#!/usr/bin/env bash
# Clariden, from the repo root: the control-kernel simulations behind table.py.
#   ACCOUNT=<proj> bash ablations/kernel_controls/run.sh [pair ...]
# then copy artifacts/simulations/*_{shuffle,block,scalar}*.json to ablations/kernel_controls/simulations/.
set -euo pipefail
pairs=("$@")
[ ${#pairs[@]} -gt 0 ] || pairs=(math_qwen25_1_5b math_qwen25_7b_sgd_drgrpo math_llama31_8b_base_bs120
                               mbpp_qwen25_coder_1_5b)
for pair in "${pairs[@]}"; do
  T=$(python3 -c "import json; print(json.load(open('results/simulations/$pair.json'))['steps'])")  # as long as the paper's
  for kernel in shuffle0 shuffle1 shuffle2 block scalar; do
    SCRIPT=ablations/kernel_controls/simulate.py \
      sbatch --account="$ACCOUNT" slurm/04_simulate.sbatch "$pair" train_max_steps=$T --kernel "$kernel"
  done
done
