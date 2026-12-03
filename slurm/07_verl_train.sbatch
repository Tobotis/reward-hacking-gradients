#!/usr/bin/env bash
# One verl GRPO run: a judge's reward, or the oracle's (no verifier = a clean run).
#   sbatch --account=<proj> slurm/07_verl_train.sbatch <experiment> [judge:<atom>[@tau]] [key=value ...] [--tag <tag>]
# reads:  the model, dataset and judge model from the HF hub; banks/<stem>.jsonl if present (prefix check)
# writes: adapters/<experiment>/<run>/ (training data, checkpoints, rollouts), a W&B run,
#         logs/judge_server_<jobid>.out
#SBATCH --job-name=errverif-verl
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --exclusive
#SBATCH --time=12:00:00
#SBATCH --output=logs/slurm-%x-%j.out
set -euo pipefail
ulimit -c 0                 # no multi-GB core dumps when vLLM dies
VENV="${VENV:-$PWD/.venv-cluster}"
[ -d "$VENV" ] || { echo "no venv at $VENV -- run slurm/setup.sh, or set VENV=" >&2; exit 1; }

srun --environment=errverif bash -c '
  set -euo pipefail
  unset SLURM_EDF_EXPANDED   # holds the expanded EDF, with the W&B key; W&B records every SLURM_* variable
  source "$0/bin/activate"
  python scripts/07_verl_train.py --n-gpus "$(nvidia-smi -L | wc -l)" --config "$@"
' "$VENV" "$@"
