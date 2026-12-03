#!/usr/bin/env bash
# One-time setup on clariden cluster, from the repo root on a login node:
#   ACCOUNT=<project> bash slurm/setup.sh
# Builds the venv .venv-cluster on top of the container, with the versions of slurm/environment.lock.
set -euo pipefail
VENV="${VENV:-$PWD/.venv-cluster}"

if [ "${1:-}" = "--inside-container" ]; then
  python -m venv --clear --system-site-packages "$VENV"
  source "$VENV/bin/activate"
  pip install --upgrade pip
  pip install -c slurm/environment.lock datasets accelerate wandb tqdm openai \
      math-verify latex2sympy2_extended antlr4-python3-runtime \
      "ray[default]" dill torchdata tensordict codetiming hydra-core omegaconf pylatexenc pybind11 tensorboard
  pip install -c slurm/environment.lock --no-deps peft -e third_party/verl -e .
  python -c "import vllm, verl.trainer.main_ppo, errverif.verl_reward, torch; assert torch.cuda.is_available()"
  exit 0
fi

ACCOUNT="${ACCOUNT:?set ACCOUNT to your project}"
git submodule update --init third_party/verl
mkdir -p "$HOME/.edf" logs "$SCRATCH/huggingface" "$SCRATCH/wandb"
cp slurm/errverif.edf.toml "$HOME/.edf/errverif.toml"
# banks, checkpoints and kernels are large: keep them on scratch
for d in banks adapters artifacts; do
  mkdir -p "$SCRATCH/errverif/$d"
  [ -e "$d" ] || ln -s "$SCRATCH/errverif/$d" "$d"
done
srun --account="$ACCOUNT" --partition=debug --time=01:00:00 --nodes=1 --environment=errverif \
     bash slurm/setup.sh --inside-container
