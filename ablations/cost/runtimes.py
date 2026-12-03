"""App. F.9: per paper run, its GPUs, Slurm job and how W&B's clock splits into start, steps, validation and save,
from W&B into measured/runtimes.json.

  uv run python ablations/cost/runtimes.py
"""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import wandb

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
api = wandb.Api(timeout=180)


def reading_steps(cell, r):
    """the steps at which the run's accuracy was read: validation on MATH, every graded batch on MBPP+"""
    if r.get("val_curve"):
        return [s for s, _, _ in r["val_curve"]]
    f = ROOT / "results/rollout_oracle" / cell / f"{r['arm'].replace(':', '-')}.json"
    return sorted(int(s) for s in json.loads(f.read_text())["steps"])


def describe(path, steps):
    """one run: its GPUs, its Slurm job, and how its time splits, with the training time up to each of the given steps"""
    x = api.run(path)
    # a run stopped before its last step has no save, and a row can lack a timing: both count as zero seconds
    saves = {h["_step"]: h.get("timing_s/save_checkpoint") or 0 for h in x.scan_history(keys=["_step", "timing_s/save_checkpoint"])}
    rows = sorted((h["_step"], h["timing_s/step"] or 0, h["timing_s/testing"] or 0)
                  for h in x.scan_history(keys=["_step", "timing_s/step", "timing_s/testing"]))
    trained, total = {}, 0.0
    for t, step, _ in rows:
        total += step - saves.get(t, 0)
        trained[t] = total
    last = rows[-1][0]
    runtime = x.summary["_runtime"]
    validation = sum(test for _, _, test in rows)
    checkpoint = sum(saves.values())
    slurm = x.metadata.get("slurm") or {}
    return dict(id=x.id, gpu=x.metadata["gpu"], gpus=x.metadata["gpu_count"],
                slurm_job=slurm["job_id"] if slurm.get("cluster_name") == "clariden" else None, runtime=round(runtime),
                checkpoint=round(checkpoint), validation=round(validation), passes=sum(test > 0 for _, _, test in rows),
                start=round(runtime - total - checkpoint - validation),
                steps={t: round(trained[t]) for t in sorted({*steps, last}) if 0 < t <= last})


out = {}
for f in sorted((ROOT / "results/val_wandb").glob("*.json")):
    d = json.loads(f.read_text())
    runs = d["runs"]
    with ThreadPoolExecutor(8) as ex:
        split = list(ex.map(describe, [f"{d['entity']}/{r['project']}/{r['id']}" for r in runs],
                            [reading_steps(f.stem, r) for r in runs]))
    out[f.stem] = [dict(arm=r["arm"], **s) for r, s in zip(runs, split)]
(HERE / "measured/runtimes.json").write_text(json.dumps(out, indent=0) + "\n")
