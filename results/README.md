# Results

This directory contains the data behind the paper's tables and figures, one file per model-task pair (`<pair>` is a config in `errverif/config.py`).
 Verifiers are named `judge:<model>-<template>[@<tau>]`, threshold 0.5 without `@<tau>`.

- `simulations/<pair>.json`: the simulated training of all 126 verifiers (`scripts/04_simulate.py`).
  `trajectories[<verifier>]["seeds"]["0"][<metric>][t]` after `t` updates:
  - `oracle`: predicted accuracy
  - `V`: the verifier's expected reward
  - `rho`: share of the rewarded probability mass on false positives
  - `ent`: policy entropy over each prompt's bank completions, averaged over prompts
  - `gnorm`: norm of the update
- `val_wandb/<pair>.json`: one entry per training run (`scripts/08_export_runs.py`).
  - `arm`: the verifier
  - `id`, `project`: the W&B run
  - `final`: metrics of the last validation. On MATH, `final["oracle/mean@8"]` is the measured accuracy
  - `val_curve`: `[step, accuracy, verifier reward]` at each validation (MATH)
  - `y_step`: the step of the last validation (MATH)
  - `oracle_from_trainer_log`: for three Qwen2.5-1.5B runs whose logger died before step 300, the accuracy the trainer printed
- `train_wandb/<pair>.json`: each run's verl settings and its training curve, one row per step:
  `[step, reward, grad_norm, response_length, response_clip_ratio]` (`scripts/08_export_runs.py`)
- `rollout_oracle/<pair>/<run>.json`: MBPP+ only, the training rollouts graded by the EvalPlus tests
  (`scripts/09_grade_rollouts.py`). `steps[<step>]` is `{n, oracle, noisy, fp}`:
  - `n`: rollouts
  - `oracle`: share that pass the tests
  - `noisy`: share the verifier rewards
  - `fp`: share it rewards wrongly

  The `oracle` of the last step is the run's measured accuracy.
- `rates/<pair>/judge_rates.json`: `{"<model>-<template>@<tau>": [TPR, FPR]}` on the pair's bank
  (`scripts/05_verifier_rates.py`)
- `rates/<pair>/prompt_precision.json`: `{"<model>-<template>@<tau>": per-prompt precision}`, the precision within
  each prompt of the bank averaged over the prompts; a prompt on which the verifier accepts nothing counts with its
  share of correct completions (`scripts/05_verifier_rates.py`)
- `selected_verifiers_<pair>.json`: the 21 verifiers trained on the pairs that don't train all 126,
  one random threshold per judge and template (`scripts/06_select_verifiers.py`)
