# Running on Clariden Alps Cluster

## Setup (once, on a login node, from the repo root)

```bash
export WANDB_API_KEY=<key>
ACCOUNT=<proj> bash slurm/setup.sh
```

## Stages

```bash
# 01 bank
sbatch --account=<proj> slurm/01_generate_banks.sbatch <experiment> [key=value ...]

# 02 judge verdicts, all judges of one model per job
sbatch --account=<proj> slurm/02_grade_bank.sbatch <experiment> "<judge> [<judge> ...]" [key=value ...]

# 03 kernel sketch Z (big banks: SHARDS=32 ... --array=0-7)
SHARDS=<n> sbatch --account=<proj> --array=0-<jobs-1> slurm/03_build_Z.sbatch <experiment> [key=value ...] [--tf32]

# 04 simulation (normally run locally instead)
sbatch --account=<proj> slurm/04_simulate.sbatch <experiment> [04 flags ...]

# 07 one training run (no verifier = clean run)
sbatch --account=<proj> slurm/07_verl_train.sbatch <experiment> [judge:<atom>[@tau]] [key=value ...] [--tag <tag>]

# 09 oracle-grade a finished run's rollouts
sbatch --account=<proj> slurm/09_grade_rollouts.sbatch <experiment> <run> [<run> ...]
```

Resubmitting 01, 02 or 03 only recomputes the shards that are missing.
