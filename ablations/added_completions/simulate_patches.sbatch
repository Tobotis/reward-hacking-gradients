#!/usr/bin/env bash
#   sbatch ablations/added_completions/simulate_patches.sbatch [--runs ...]
#SBATCH --job-name=errverif-added-sim
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --exclusive
#SBATCH --time=12:00:00
#SBATCH --output=logs/slurm-%x-%j.out
set -euo pipefail
ulimit -c 0
mkdir -p logs

export VENV="${VENV:-$PWD/.venv-cluster}"
[ -d "$VENV" ] || { echo "no venv at $VENV -- run slurm/setup.sh, or set VENV=" >&2; exit 1; }

srun --environment=errverif bash -c '
  set -euo pipefail
  source "$VENV/bin/activate"
  python ablations/added_completions/simulate_patches.py --config math_qwen25_7b_sgd_drgrpo \
    --device cuda "$@"
' _ "$@"
