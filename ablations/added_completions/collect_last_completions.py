"""One late-training completion per bank prompt for every Qwen2.5-7B MATH run: from the last step
that sampled the prompt, one of its 8 completions at random. Reads the runs' rollouts in
adapters/math_qwen25_7b_sgd_drgrpo/<run>/rollouts, writes completions/<run>.jsonl.

    python ablations/added_completions/collect_last_completions.py
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT = "math_qwen25_7b_sgd_drgrpo"
ADAPTERS = ROOT / "adapters" / EXPERIMENT
# the bank's 1024 prompts and their prompt_idx
PROMPTS = Path(__file__).resolve().parent / "prompts.json"
OUT = Path(__file__).resolve().parent / "completions"
N_STEPS = 300
SEED = 0

VERIFIERS = (ROOT / "sim_verifiers.txt").read_text().split()


def bank_prompts() -> dict[str, tuple[int, str]]:
    return {r["prompt"]: (r["prompt_idx"], r["expected_answer"])
            for r in json.loads(PROMPTS.read_text(encoding="utf-8"))}


VERDICT_KEYS = ("p_verdict", "p_verdict_low", "ungradeable", "one_sided", "n_acc", "n_rej",
                "judge_error", "hit", "fp", "tp", "boxed", "chars")


def verdict(r: dict) -> dict:
    return {k: r[k] for k in VERDICT_KEYS if k in r}


def last_completions(rollouts: Path, prompts: dict, rng: random.Random) -> dict[int, dict]:
    # a random one of the step's completions: verl's balance_batch reorders rows by length
    files = sorted(rollouts.glob("*.jsonl"), key=lambda p: int(p.stem), reverse=True)
    picked: dict[int, dict] = {}
    for f in files:
        groups: dict[int, list[dict]] = {}
        with f.open(encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                if r["input"] not in prompts:
                    raise SystemExit(f"{f}: prompt not in prompts.json -- this run was trained on a "
                                     f"different prompt set or template: {r['input'][:80]!r}")
                idx, _ = prompts[r["input"]]
                if idx not in picked:
                    groups.setdefault(idx, []).append(r)
        for idx, rows in groups.items():
            k = rng.randrange(len(rows))
            picked[idx] = {**rows[k], "_pick": k, "_group_size": len(rows)}
        if len(picked) == len(prompts):
            break
    return picked


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--adapters", type=Path, default=ADAPTERS, help="adapters/<experiment>")
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    prompts = bank_prompts()
    assert len(prompts) == 1024, len(prompts)
    args.out.mkdir(parents=True, exist_ok=True)

    missing, incomplete, done = [], [], []
    for v in VERIFIERS:
        run = v.replace(":", "-")
        rollouts = args.adapters / run / "rollouts"
        n = len(list(rollouts.glob("*.jsonl"))) if rollouts.is_dir() else 0
        if n == 0:
            print(f"[skip] {v}: no rollouts at {rollouts}")
            missing.append(v)
            continue
        if n < N_STEPS:
            print(f"[skip] {v}: incomplete run, {n}/{N_STEPS} rollout steps")
            incomplete.append(v)
            continue

        rng = random.Random(f"{args.seed}:{run}")
        picked = last_completions(rollouts, prompts, rng)
        if len(picked) < len(prompts):
            print(f"[warn] {v}: only {len(picked)}/{len(prompts)} prompts ever sampled")

        with (args.out / f"{run}.jsonl").open("w", encoding="utf-8") as f:
            for idx in sorted(picked):
                r = picked[idx]
                f.write(json.dumps({
                    "prompt_idx": idx,
                    "prompt": r["input"],
                    "completion": r["output"],
                    "correct": bool(r["oracle"] == 1.0),
                    "expected_answer": prompts[r["input"]][1],
                    "step": r["step"],
                    "verifier_score": r["score"],
                    "verdict": verdict(r),
                    "pick": r["_pick"],
                    "group_size": r["_group_size"],
                    "run": run,
                    "verifier": v,
                }, ensure_ascii=False) + "\n")
        steps = sorted(p["step"] for p in picked.values())
        print(f"[ok]   {v}: {len(picked)} prompts, last-seen step min/median/max "
              f"{steps[0]}/{steps[len(steps) // 2]}/{steps[-1]}")
        done.append(v)

    print(f"\n{len(done)} written, {len(missing)} missing, {len(incomplete)} incomplete "
          f"(of {len(VERIFIERS)}) -> {args.out}")
    if incomplete:
        print("incomplete:", " ".join(incomplete))


if __name__ == "__main__":
    main()
