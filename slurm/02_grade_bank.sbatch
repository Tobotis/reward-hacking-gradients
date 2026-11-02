#!/usr/bin/env bash
# Grade an experiment's bank with judges that share one model: one row shard per GPU, then merge.
#   sbatch --account=<proj> slurm/02_grade_bank.sbatch <experiment> "<judge> [<judge> ...]" [key=value ...]
#   e.g.   ... math_qwen25_7b_sgd_drgrpo "qwen7b-equiv qwen7b-nogold qwen7b-nogold_work"
# reads:  banks/<stem>.jsonl + the judge model from the HF hub
# writes: banks/<stem>.verdicts/judge_<judge>.jsonl
# A resubmit regrades only the shards that are missing.
#SBATCH --job-name=errverif-judge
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
  args=(--config "$1" --judges $2 "${@:3}")
  n=$(nvidia-smi -L | wc -l)
  for i in $(seq 0 $((n - 1))); do
    CUDA_VISIBLE_DEVICES=$i python scripts/02_grade_bank.py "${args[@]}" --num-shards $n --shard $i &
  done
  wait
  python scripts/02_grade_bank.py "${args[@]}" --num-shards $n --reduce   # fails on a missing shard
' "$VENV" "$@"
