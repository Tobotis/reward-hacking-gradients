"""Sketch each run's donor completions at theta_0 into patches/<run>_k<k>.pt.

    python ablations/added_completions/build_patch.py --config math_qwen25_7b_sgd_drgrpo [--num-shards S --shard i]

Each donor replaces a random bank row with the same prompt and the same label, so the bank's labels
stay exact. `hit` is the reward the run's own verifier paid the donor in training.
"""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

import torch
from transformers import AutoTokenizer

from errverif.banks import _pack_tensors, bank_paths
from errverif.config import parse_config_cli
from errverif.data import policy_prompt_ids
from errverif.gram import K_PER_LAYER, collect_sketch_rows, sketch_path

HERE = Path(__file__).resolve().parent
COMPLETIONS = HERE / "completions"
VERIFIERS = HERE.parents[1] / "sim_verifiers.txt"
PATCHES = HERE / "patches"
SEED = 0


def replaced_rows(bank_jsonl: Path, seed: int) -> dict[tuple[int, bool], int]:
    groups: dict[tuple[int, bool], list[int]] = {}
    with bank_jsonl.open(encoding="utf-8") as f:
        for i, line in enumerate(f):
            r = json.loads(line)
            assert r["sample_idx"] == i
            groups.setdefault((int(r["prompt_idx"]), bool(r["correct"])), []).append(i)
    return {key: rows[random.Random(f"{seed}:{key[0]}:{int(key[1])}").randrange(len(rows))]
            for key, rows in groups.items()}


def tokenise(rows: list[dict], tok, cfg) -> tuple[list[list[int]], list[list[int]]]:
    cap = cfg.max_completion_tokens
    prompt_ids, completion_ids = [], []
    for r in rows:
        c = tok.encode(r["completion"], add_special_tokens=False)[:cap]
        prompt_ids.append(policy_prompt_ids(r["prompt"], tok, cfg))
        completion_ids.append(c + [tok.eos_token_id] if len(c) < cap else c)
    return prompt_ids, completion_ids


def main():
    cfg, argv = parse_config_cli()
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=None)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--seed", type=int, default=SEED, help="for choosing the replaced rows")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)

    kernel = sketch_path(cfg, K_PER_LAYER)
    if not kernel.exists():
        raise SystemExit(f"no kernel manifest for this config's bank: {kernel.name}")

    km = json.loads(kernel.read_text())
    k, dtype, tf32 = km["k_per_layer"], km["dtype"], bool(km.get("tf32", False))   # as the kernel was built
    print(f"kernel {kernel.name}: k_per_layer={k} dtype={dtype} tf32={tf32} "
          f"sketch_dim={km['sketch_dim']}")

    runs = sorted(args.runs or [v.replace(":", "-") for v in VERIFIERS.read_text().split()])
    missing = [run for run in runs if not (COMPLETIONS / f"{run}.jsonl").exists()]
    if missing:
        raise SystemExit(f"no completions for {len(missing)} run(s): {' '.join(missing)}")
    runs = runs[args.shard::args.num_shards]
    PATCHES.mkdir(exist_ok=True)

    out = {run: PATCHES / f"{run}_k{k}.pt" for run in runs}
    if not args.overwrite:
        runs = [run for run in runs if not out[run].exists()]
    if not runs:
        print("nothing to do")
        return

    bank_jsonl, _ = bank_paths(cfg, require=True)
    victim = replaced_rows(bank_jsonl, args.seed)       # (prompt_idx, correct) -> bank row
    tok = AutoTokenizer.from_pretrained(cfg.model_id, revision=cfg.model_revision)

    for run in runs:
        rows = [json.loads(line) for line in (COMPLETIONS / f"{run}.jsonl").open(encoding="utf-8")]
        missing = [r["prompt_idx"] for r in rows if (r["prompt_idx"], r["correct"]) not in victim]
        if missing:
            raise SystemExit(f"{run}: no same-label bank row for prompts {missing[:10]}")
        bt = _pack_tensors(*tokenise(rows, tok, cfg), tok)
        n = len(rows)
        print(f"=== {run}: {n} rows")
        Z, ktot = collect_sketch_rows(cfg, bt, torch.arange(n), k_per_layer=k,
                                      dtype=dtype, device=args.device, tf32=tf32)
        if ktot != km["sketch_dim"]:
            raise SystemExit(f"sketch_dim {ktot} != kernel's {km['sketch_dim']}")
        torch.save({
            "row_index": torch.tensor([victim[(r["prompt_idx"], r["correct"])] for r in rows]),
            "sketch_z": Z,
            "prompt_idx": torch.tensor([r["prompt_idx"] for r in rows]),
            "correct": torch.tensor([r["correct"] for r in rows]),
            "hit": torch.tensor([bool(r["verifier_score"]) for r in rows]),
            "metadata": {"run": run, "verifier": rows[0]["verifier"],
                         "kernel": kernel.name, "bank": bank_jsonl.name,
                         "k_per_layer": k, "sketch_dim": ktot, "dtype": dtype, "tf32": tf32,
                         "model_id": cfg.model_id, "model_revision": cfg.model_revision,
                         "seed": args.seed, "n_rows": n,
                         "completions": f"completions/{run}.jsonl"},
        }, tmp := out[run].with_suffix(".pt.tmp"))
        os.replace(tmp, out[run])
        print(f"wrote {out[run].name}  ({n} rows)")


if __name__ == "__main__":
    main()
