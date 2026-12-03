#!/usr/bin/env bash
# Clariden, from the repo root: the paper's simulation again, keeping the policy at the steps in steps.json.
#   ACCOUNT=<proj> bash ablations/labels/run.sh [pair ...]
# then copy the policy/<simulation>.policy.{npy,npz} it writes to artifacts/simulations/policy/ here.
set -euo pipefail
pairs=("$@")
[ ${#pairs[@]} -gt 0 ] || pairs=(math_qwen25_1_5b math_qwen25_7b_sgd_drgrpo math_llama31_8b_base_bs120
                               mbpp_qwen25_coder_1_5b)
for pair in "${pairs[@]}"; do
  steps=$(python3 -c "import json; print(*json.load(open('ablations/labels/steps.json'))['$pair'])")
  T=$(python3 -c "import json; print(json.load(open('results/simulations/$pair.json'))['steps'])")  # as long as the paper's
  sbatch --account="$ACCOUNT" slurm/04_simulate.sbatch "$pair" train_max_steps=$T --keep-policy $steps
done
