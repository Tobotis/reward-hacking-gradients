#!/usr/bin/env bash
# Simulate an experiment on one GPU (normally run 04 locally instead).
#   sbatch --account=<proj> slurm/04_simulate.sbatch <experiment> [key=value ...] [--n-prompts P ...]
#          [--keep-policy STEP ...]
# reads:  artifacts/grams/<stem>_k2048_sketch.json + its shards, banks/<stem>.jsonl + <stem>.verdicts/
# writes: artifacts/simulations/simulate_pred_<...>.json (and .policy.npy|.npz with --keep-policy)
# SCRIPT=<path> runs another script with the same arguments (ablations/kernel_controls/simulate.py)
#SBATCH --job-name=errverif-simulate
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --time=02:00:00
#SBATCH --output=logs/slurm-%x-%j.out
set -euo pipefail
ulimit -c 0                                        # no multi-GB core dumps
VENV="${VENV:-$PWD/.venv-cluster}"
[ -d "$VENV" ] || { echo "no venv at $VENV -- run slurm/setup.sh, or set VENV=" >&2; exit 1; }

srun --environment=errverif bash -c '
  set -euo pipefail
  source "$0/bin/activate"
  python "${SCRIPT:-scripts/04_simulate.py}" --config "$@" --device cuda
' "$VENV" "$@"
