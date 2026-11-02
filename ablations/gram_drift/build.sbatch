#!/usr/bin/env bash
#   sbatch ablations/gram_drift/build.sbatch      (after merge.sbatch)
#SBATCH --job-name=drift-build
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
export MERGED="${MERGED:-$SCRATCH/errverif/merged/math_qwen25_7b_sgd_drgrpo}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
# late-training completions are long: recompute activations above 1024 tokens
export ERRVERIF_CKPT_ABOVE_TOKENS="${ERRVERIF_CKPT_ABOVE_TOKENS:-1024}"
export Z_GPUS="${Z_GPUS:-0 1 2 3}"

srun --environment=errverif bash -c '
  set -euo pipefail
  source "$VENV/bin/activate"
  A=artifacts/ablations/gram_drift
  STEM=qwen2_5_7b_math_tok4096_tmp1_tp1_ct0_pt65a959_p1024m256s43
  tasks=()
  while read -r run slug; do
    for s in 0 1 2 3; do
      [ -f "$A/grams/${STEM}_t300_${slug}_k2048_sketchZ${s}of32.pt" ] || tasks+=("$run $slug $s")
    done
  done < ablations/gram_drift/verifiers.txt
  gpus=($Z_GPUS); n=${#gpus[@]}; pids=()
  for w in $(seq 0 $(( n - 1 ))); do
    (
      for ((t = w; t < ${#tasks[@]}; t += n)); do
        read -r run slug s <<< "${tasks[$t]}"
        CUDA_VISIBLE_DEVICES=${gpus[$w]} python scripts/03_build_Z.py \
          --config math_qwen25_7b_sgd_drgrpo bank_samples=256 artifacts_dir=$A \
          --model-path "$MERGED/$run" --tag "_t300_$slug" \
          --num-shards 32 --shard "$s" --k-per-layer 2048 --tf32
      done
    ) &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p"; done
'
