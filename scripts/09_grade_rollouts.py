"""
Grade a finished run's training rollouts with the oracle (MBPP+: the unit tests), which is too slow
to run inside a judge run's training.

Writes results/rollout_oracle/<experiment>/<run>.json
"""

import argparse
import json
from pathlib import Path

from errverif.config import load_config
from errverif.data import oracle_all

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=Path, help="adapters/<experiment>/<run>")
    ap.add_argument("--out", type=Path, default=Path("results/rollout_oracle"))
    ap.add_argument("--tag", default="", help="the run's tag, left out of the file name")
    args = ap.parse_args()

    rollouts = args.run_dir if args.run_dir.name == "rollouts" else args.run_dir / "rollouts" # must end in rollouts
    run = rollouts.resolve().parent
    # the run's own spec (07 writes it); runs from before it existed: the bare name,
    # since the path is adapters/<experiment>/<run>
    spec_file = run / "config_spec.txt"
    spec = spec_file.read_text() if spec_file.exists() else run.parent.name
    cfg = load_config(spec)

    files = sorted(rollouts.glob("*.jsonl"), key=lambda p: int(p.stem))

    # <step>.jsonl holds verl's dump of that step's rollouts, one per line: the completion
    # ("output"), its gold answer ("gts"), the reward the run paid ("score") and our telemetry

    if not files:
        raise SystemExit(f"no rollouts under {rollouts}")

    rows_of = {f.stem: [json.loads(l) for l in f.open()] for f in files}
    flat = [r for f in files for r in rows_of[f.stem]]
    print(f"grading {len(flat)} completion(s) over {len(files)} step(s)...", flush=True)

    graded = oracle_all(cfg.task, [r["output"] for r in flat], [r["gts"] for r in flat])

    out, at = {}, 0
    for f in files:
        rows = rows_of[f.stem]
        n = len(rows)
        correct = graded[at:at + n]
        at += n
        rewarded = [bool(r["score"]) for r in rows]                         # scored by judge
        acc = sum(correct) / n                                              # accuracy
        fp = sum(w and not c for w, c in zip(rewarded, correct)) / n        # rate of false positives (not FPR)

        out[f.stem] = {"n": n, "oracle": acc, "noisy": sum(rewarded) / n, "fp": fp}
        print(f"step {f.stem:>4}  n={n:<5} oracle={acc:.4f}  noisy={out[f.stem]['noisy']:.4f}  fp={fp:.4f}",
              flush=True)

    dest = args.out / cfg.experiment
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / f"{run.name.removesuffix('_' + args.tag) if args.tag else run.name}.json"
    path.write_text(json.dumps({"experiment": cfg.experiment, "run": run.name,
                                "steps": out}, indent=2) + "\n")
    print(f"\n{len(out)} step(s) -> {path}")


if __name__ == "__main__":
    main()
