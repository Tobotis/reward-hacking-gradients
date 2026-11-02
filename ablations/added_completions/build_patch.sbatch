#!/usr/bin/env bash
#   sbatch ablations/added_completions/build_patch.sbatch [--runs ...]
#SBATCH --job-name=errverif-added-patch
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
export Z_GPUS="${Z_GPUS:-0 1 2 3}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
# late-training completions are long: recompute activations above 1024 tokens
export ERRVERIF_CKPT_ABOVE_TOKENS="${ERRVERIF_CKPT_ABOVE_TOKENS:-1024}"

srun --environment=errverif bash -c '
  set -euo pipefail
  source "$VENV/bin/activate"
  gpus=($Z_GPUS); n=${#gpus[@]}
  pids=()
  for i in $(seq 0 $(( n - 1 ))); do
    CUDA_VISIBLE_DEVICES="${gpus[$i]}" python ablations/added_completions/build_patch.py \
      --config math_qwen25_7b_sgd_drgrpo --num-shards "$n" --shard "$i" "$@" &
    pids+=($!)
  done
  failed=()
  for i in "${!pids[@]}"; do wait "${pids[$i]}" || failed+=("$i"); done
  [ "${#failed[@]}" -eq 0 ] || { echo "!! shard(s) ${failed[*]} failed; resubmit to finish" >&2; exit 1; }
  echo "all patches written"
' _ "$@"
