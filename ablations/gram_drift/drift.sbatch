#!/usr/bin/env bash
#   sbatch ablations/gram_drift/drift.sbatch      (after build.sbatch)
#SBATCH --job-name=drift-simulate
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --exclusive
#SBATCH --time=04:00:00
#SBATCH --output=logs/slurm-%x-%j.out
set -euo pipefail
mkdir -p logs
export VENV="${VENV:-$PWD/.venv-cluster}"

srun --environment=errverif bash -c '
  set -euo pipefail
  source "$VENV/bin/activate"
  python ablations/gram_drift/drift.py --config math_qwen25_7b_sgd_drgrpo --device cuda
'
