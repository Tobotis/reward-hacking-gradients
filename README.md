# Predicting Reward Hacking in RLVR Requires Accounting for Gradient Geometry

We sample a bank of completions from the base policy, sketch the
policy's tangent kernel on it, and simulate linearized RLVR (Dr. GRPO with SGD) for many LLM-judge
verifiers at once. We compare the simulated accuracy with the accuracy after RLVR training with
each verifier, in 315 runs on five model-task pairs (MATH and MBPP+).

## Tables and figures

The paper's results are computed from the data in `results/` and `ablations/`, on a CPU. They can be reproduced with the following commands:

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
| Appendix F.1, Figures 6 and 7 | `ablations/bank_size/` |
| Appendix F.2, Table 3 | `ablations/entropy/` |
| Appendix F.2, Figures 8 and 9 | `ablations/readout/` |
| Appendix F.3 | `ablations/added_completions/` |
| Appendix F.4, Figure 10 | `ablations/gram_drift/` |
| Appendix F.5 | `ablations/large_k/` |

[`results/README.md`](results/README.md) describes the data. The README of each folder lists its
scripts and the data they read.

## Pipeline

The scripts in `scripts/` made the data.
Scripts 01–07 take `--config <pair>`, one of the configurations in [`errverif/config.py`](errverif/config.py).

| script | what | where |
|---|---|---|
| `01_generate_banks.py` | completions of the base policy, graded by the oracle | `banks/` |
| `02_grade_bank.py` | judges' verdicts on the bank | `banks/` |
| `03_build_Z.py` | sketches of each completions' gradients | `artifacts/grams/` |
| `04_simulate.py` | the simulated training with each verifier | `artifacts/simulations/`, copied to `results/simulations/` |
| `05_verifier_rates.py` | each verifier's TPR and FPR on the bank | `results/rates/` |
| `06_select_verifiers.py` | the 21 verifiers trained on Llama-3.1-8B and on MBPP+ | `results/selected_verifiers_<pair>.json` |
| `07_verl_train.py` | one training run | `adapters/` |
| `08_export_runs.py` | export the run data from wandb | `results/val_wandb/`, `results/train_wandb/` |
| `09_grade_rollouts.py` | MBPP+, the training rollouts, graded by the unit tests | `results/rollout_oracle/` |

A verifier `judge:<model>-<template>@<tau>` accepts a completion when the judge's
P(yes) / (P(yes) + P(no)) exceeds τ. The file `sim_verifiers.txt` lists the 126 verifiers.
The banks, kernels and checkpoints are not included.

Training runs verl v0.8.0, unmodified, from the submodule `third_party/verl`. `07_verl_train.py`
writes the data and the verl settings, and [`errverif/verl_reward.py`](errverif/verl_reward.py)
computes the reward.

## Environments

- Local: `uv sync` installs `pyproject.toml` at the versions of `uv.lock` (Python 3.12, PyTorch for
  the CPU). This is enough for the tables and figures, and for scripts 04–06, 08 and 09.
- Cluster: the jobs in `slurm/` run the GPU stages on the GH200 nodes, in the NGC
  vLLM container of `slurm/errverif.edf.toml` with the packages of `slurm/environment.lock`.
  [`slurm/README.md`](slurm/README.md) describes the setup and the jobs.

## License

MIT, see [`LICENSE`](LICENSE). The verl submodule keeps its own Apache-2.0 license.
`ablations/added_completions/` contains problems from the [MATH dataset](https://github.com/hendrycks/math)
(MIT license, Copyright (c) 2021 Dan Hendrycks).
