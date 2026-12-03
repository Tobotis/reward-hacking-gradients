#!/usr/bin/env bash
# Sample an experiment's pi_0 bank: one prompt shard per GPU, then merge.
#   sbatch --account=<proj> slurm/01_generate_banks.sbatch <experiment> [key=value ...]
# reads:  the model + dataset from the HF hub     writes: banks/<slug>_p<P>m<M>s<seed>.{jsonl,pt}
# A resubmit regenerates only the shards that are missing.
#SBATCH --job-name=errverif-banks
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --exclusive
#SBATCH --time=12:00:00
#SBATCH --output=logs/slurm-%x-%j.out



set -euo pipefail
ulimit -c 0                                        # no multi-GB core dumps when vLLM dies
VENV="${VENV:-$PWD/.venv-cluster}"
[ -d "$VENV" ] || { echo "no venv at $VENV -- run slurm/setup.sh, or set VENV=" >&2; exit 1; }

srun --environment=errverif bash -c '
  set -euo pipefail
  source "$0/bin/activate"
  n=$(nvidia-smi -L | wc -l)
  for i in $(seq 0 $((n - 1))); do
    CUDA_VISIBLE_DEVICES=$i python scripts/01_generate_banks.py --config "$@" --num-shards $n --shard $i &
  done
  wait
  python scripts/01_generate_banks.py --config "$@" --num-shards $n --reduce   # fails on a missing shard
' "$VENV" "$@"
