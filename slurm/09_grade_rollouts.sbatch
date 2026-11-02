#!/usr/bin/env bash
# Grade finished runs' training rollouts with the oracle (MBPP+: the unit tests), one python per run.
#   sbatch --account=<proj> slurm/09_grade_rollouts.sbatch <experiment> <run> [<run> ...]
# reads:  adapters/<experiment>/<run>/rollouts/<step>.jsonl
# writes: results/rollout_oracle/<experiment>/<run>.json, or as ROLLOUT_ARGS says ("--out ... --tag ...")
#SBATCH --job-name=errverif-grade-rollouts
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --time=04:00:00
#SBATCH --output=logs/slurm-%x-%j.out
set -euo pipefail
ulimit -c 0                                        # no multi-GB core dumps
VENV="${VENV:-$PWD/.venv-cluster}"
[ -d "$VENV" ] || { echo "no venv at $VENV -- run slurm/setup.sh, or set VENV=" >&2; exit 1; }

srun --environment=errverif bash -c '
  set -euo pipefail
  source "$0/bin/activate"
  exp=$1; shift; rc=0
  [ $# -gt 0 ] || { echo "no runs given" >&2; exit 1; }
  for run in "$@"; do                               # a failed run does not stop the others
    python scripts/09_grade_rollouts.py "adapters/$exp/$run" ${ROLLOUT_ARGS:-} || { echo "!! $run failed" >&2; rc=1; }
  done
  exit $rc
' "$VENV" "$@"
