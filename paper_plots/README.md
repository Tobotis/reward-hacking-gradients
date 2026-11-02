# Paper figures and table

- `table_main.py`: tab:main and the mean correlations of Section 6 ("Ranking LLM-judge verifiers",
  "Early stopping"). The figure scripts read its numbers.
- `plot_fig1.py`: Figure 1, `fig1a_youden.pdf` and `fig1b_teaser.pdf`
- `plot_scatter_pairs.py`: fig:predictions, `fig_scatter_pairs.pdf`
- `plot_scatter_7b.py`: fig:patch, `fig_scatter_7b.pdf`

Data: `results/simulations`, `results/rates`, `results/val_wandb` (MATH), `results/rollout_oracle`
(MBPP+) and, for fig:patch, `ablations/added_completions/simulations`.
