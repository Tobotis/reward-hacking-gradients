# Bank patching

Appendix "Bank patching" and the "Finite bank" paragraph of the main text (Qwen2.5-7B, MATH).
`analyse.py` prints the numbers. fig:patch is drawn by `paper_plots/plot_scatter_7b.py` from
`simulations/`.

Data: `results/val_wandb`, `results/simulations`, the donor completions in `completions/` and the
simulations on the patched banks in `simulations/`. They were made on the cluster, in order:
`collect_last_completions.py` (from the training rollouts, with `prompts.json`), `build_patch.py`
and `simulate_patches.py` (with their `.sbatch` launchers).
