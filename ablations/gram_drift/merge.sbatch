#!/usr/bin/env bash
#   sbatch ablations/gram_drift/merge.sbatch
#SBATCH --job-name=drift-merge
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --time=04:00:00
#SBATCH --output=logs/slurm-%x-%j.out
set -euo pipefail
mkdir -p logs
export VENV="${VENV:-$PWD/.venv-cluster}"
export MERGED="${MERGED:-$SCRATCH/errverif/merged/math_qwen25_7b_sgd_drgrpo}"
export ADAPTERS="${ADAPTERS:-$PWD/adapters/math_qwen25_7b_sgd_drgrpo}"

srun --environment=errverif bash -c '
  set -euo pipefail
  source "$VENV/bin/activate"
  for run in $(awk "{print \$1}" ablations/gram_drift/verifiers.txt); do
    [ -f "$MERGED/$run/config.json" ] && continue
    python -m verl.model_merger merge --backend fsdp \
      --local_dir "$ADAPTERS/$run/checkpoints/global_step_300/actor" --target_dir "$MERGED/$run"
  done
'
