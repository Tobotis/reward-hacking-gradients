# Predicting Reward Hacking in RLVR Requires Accounting for Gradient Geometry

Gradient sketches: https://huggingface.co/datasets/tobistei/reward-hacking-gradients-sketches

Banks and other data: https://huggingface.co/datasets/tobistei/reward-hacking-gradients-data



## Tables and figures

The results for the paper are computed from the data in `results/` and `ablations/`, on a CPU. 

The main results can be reproduced with the following commands:

```bash
uv sync
uv run python paper_plots/table_main.py
```

| paper | code |
| --- | --- |
| Figure 1 | `paper_plots/plot_fig1.py` |
| Figure 3 | `paper_plots/plot_scatter_pairs.py` |
| Figure 4 | `paper_plots/plot_scatter_7b.py` |
| Table 2 and the correlations in Section 6 | `paper_plots/table_main.py` |
| Appendix E, further confusion-matrix statistics | `paper_plots/confusion_stats.py` |
| Appendix F.1, Figures 6 and 7 | `ablations/bank_size/` |
| Appendix F.2, Table 3 | `ablations/entropy/` |
| Appendix F.2, Figures 8 and 9 | `ablations/readout/` |
| Appendix F.3 | `ablations/added_completions/` |
| Appendix F.4, Figure 10 | `ablations/gram_drift/` |
| Appendix F.5 | `ablations/large_k/` |
| Appendix F.6, oracle label budget | `ablations/labels/` |
| Appendix F.7, kernel controls | `ablations/kernel_controls/` |
| Appendix F.8, uncertainty | `ablations/uncertainty/` |
| Appendix F.9, compute cost | `ablations/cost/` |


## Pipeline

The scripts in `scripts/` produce the data.
Scripts 01-07 take `--config <pair>`, one of the configurations in [`errverif/config.py`](errverif/config.py).

| script | what | where |
|---|---|---|
| `01_generate_banks.py` | sampled completions from the base policy, graded by the oracle | `banks/` |
| `02_grade_bank.py` | run LLM judges to obtain verdicts on a bank | `banks/` |
| `03_build_Z.py` | compute the gradient sketches (that are used for simulation) | `artifacts/grams/` |
| `04_simulate.py` | the simulated training with each verifier | `artifacts/simulations/`, manually copied to `results/simulations/` |
| `05_verifier_rates.py` | compute each verifier's TPR, FPR and per-prompt precision on the bank | `results/rates/` |
| `06_select_verifiers.py` | the 21 verifiers trained on Llama-3.1-8B and the MBPP+ settings | `results/selected_verifiers_<pair>.json` |
| `07_verl_train.py` | run one training run | `adapters/` |
| `08_export_runs.py` | export the run data from wandb | `results/val_wandb/`, `results/train_wandb/` |
| `09_grade_rollouts.py` | for MBPP+, the training rollouts need to graded by the unit tests to obtain the oracle labels (we run this asynchornously afterewards) | `results/rollout_oracle/` |

A verifier `judge:<model>-<template>@<tau>` accepts a completion when the judge's
$P(\text{yes}) / (P(\text{yes}) + P(\text{no}))$ exceeds τ. 


The file `sim_verifiers.txt` lists all 126 verifiers.
Because of their size, the banks, kernels and checkpoints are not included in this repo.

Training runs with verl v0.8.0, unmodified, from the submodule `third_party/verl`.

The script `07_verl_train.py` writes the data and the verl settings, and [`errverif/verl_reward.py`](errverif/verl_reward.py) computes the reward.

## Environments

- Local: `uv sync` installs `pyproject.toml` at the versions of `uv.lock` (Python 3.12, PyTorch for
  the CPU). This is enough for the tables and figures, and for scripts 04–06, 08 and 09.
- Cluster: the jobs in `slurm/` run the GPU stages on the GH200 nodes, in the NGC
  vLLM container of `slurm/errverif.edf.toml` with the packages of `slurm/environment.lock`.
  [`slurm/README.md`](slurm/README.md) describes the setup and the jobs.

## License

MIT, see [`LICENSE`](LICENSE).

The verl submodule keeps its own Apache-2.0 license.


`ablations/added_completions/` contains problems from the [MATH dataset](https://github.com/hendrycks/math)
(MIT license, Copyright (c) 2021 Dan Hendrycks).
