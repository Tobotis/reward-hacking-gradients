#!/usr/bin/env bash
# Build an experiment's kernel factor Z, one row shard per GPU. A big bank spreads its shards over
# nodes with a job array: array task t builds shards t*ngpu .. t*ngpu+ngpu-1.
#   sbatch --account=<proj> slurm/03_build_Z.sbatch <experiment> [key=value ...] [--tf32 ...]
#   SHARDS=32 sbatch --account=<proj> --array=0-7 slurm/03_build_Z.sbatch <experiment> ...
# reads:  banks/<stem>.{jsonl,pt} + the policy model
# writes: artifacts/grams/<stem>_k<k>_sketch.json + one ..._sketchZ<i>of<n>.pt per shard
# A resubmit with the same SHARDS rebuilds only the shards that are missing.
#SBATCH --job-name=errverif-build-Z
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --exclusive
#SBATCH --time=12:00:00
#SBATCH --output=logs/slurm-%x-%j.out
set -euo pipefail
ulimit -c 0                                        # no multi-GB core dumps
VENV="${VENV:-$PWD/.venv-cluster}"
[ -d "$VENV" ] || { echo "no venv at $VENV -- run slurm/setup.sh, or set VENV=" >&2; exit 1; }

srun --environment=errverif bash -c '
  set -euo pipefail
  source "$0/bin/activate"
  ngpu=$(nvidia-smi -L | wc -l)
  n=${SHARDS:-$ngpu}; first=$(( ${SLURM_ARRAY_TASK_ID:-0} * ngpu ))
  pids=(); rc=0
  for s in $(seq $first $(( first + ngpu - 1 ))); do
    [ $s -lt $n ] || break
    CUDA_VISIBLE_DEVICES=$((s - first)) python scripts/03_build_Z.py --config "$@" --num-shards $n --shard $s &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait $p || rc=1; done   # wait for all, then fail if any shard failed
  exit $rc
' "$VENV" "$@"
