# Bank size

Appendix "Varying bank size" and the bank-size numbers in the main text (Qwen2.5-7B, MATH):

- `plot_bank_size.py`: fig:bank-size, "Fewer prompts" and "More completions"
- `plot_bank_size_scatter.py`: fig:bank-size-scatter

Data: `results/val_wandb`, `results/simulations` and the simulations: `folds/` (disjoint prompt
folds of the main 1024 x 512 bank, from `04_simulate.py --n-prompts 128 256 512`), a separately
drawn 1024 x 4096 bank (`simulate_pred_..._N4194304_...json`) and its eight 512-completion chunks
(`chunks/`).
