# Gradient-geometry drift

Appendix "Drift of gradient geometry" and the "Gradient geometry drift" paragraph of the main text
(Qwen2.5-7B, MATH).
`plot_own_kernel.py` draws fig:drift and prints its numbers.

Data: `results/val_wandb` and `results/simulations.json`, the seven runs of `verifiers.txt`
simulated on the first 128 prompts x 256 completions of the bank, with the theta_0 kernel and with
each run's theta_300 kernel. Made on the cluster, in order: `merge.sbatch` (the step-300
checkpoints), `build.sbatch` (their kernels, with `03_build_Z.py --model-path`) and `drift.sbatch`
(`drift.py`).
