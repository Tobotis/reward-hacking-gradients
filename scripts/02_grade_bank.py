from __future__ import annotations

import argparse

from errverif.config import parse_config_cli
from errverif.judge import (JUDGES, judge_bank, judge_llm, judge_max_len, judge_verdicts_path,
                            merge_verdict_shards)


def main():
    cfg, argv = parse_config_cli()                          # only for config and overrides
    ap = argparse.ArgumentParser()
    ap.add_argument("--judges", nargs="+", required=True)   # must all be one model
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--shard", type=int, default=0)         # one row shard, e.g. one per GPU
    ap.add_argument("--reduce", action="store_true")        # merge every judge's shards
    args = ap.parse_args(argv)

    names = args.judges
    unknown = [n for n in names if n not in JUDGES]
    if unknown:
        raise SystemExit(f"unknown judge(s) {unknown}, known: {sorted(JUDGES)}")

    if args.reduce:                                         # merge only
        for judge_name in names:
            merge_verdict_shards(cfg, judge_name, args.num_shards)
        return

    # one engine serves every judge in the call, so they must all be the same model
    resolved = {(JUDGES[n].model_path, JUDGES[n].model_revision) for n in names}
    if len(resolved) != 1:
        raise SystemExit(f"judges {names} span multiple models {resolved}")
    (model_path, model_rev), = resolved

    # a resubmitted job only regrades what is missing; the model is not loaded if nothing is
    todo = [n for n in names if not judge_verdicts_path(cfg, n, shard=args.shard,
                                                         num_shards=args.num_shards).exists()]
    if len(todo) < len(names):
        print(f"shard {args.shard}/{args.num_shards} already on disk for "
              f"{[n for n in names if n not in todo]}, skipped")
    if not todo:
        return

    print(f"judges={todo}, model={model_path}@{model_rev}, "
          f"shard={args.shard}/{args.num_shards}", flush=True)

    # get the vllm.LLM instance of the model, from the pair we just validated as unique
    llm = judge_llm(model_path, model_rev, judge_max_len(cfg), seed=cfg.vllm_seed)

    # grade for each judge in the bank
    for judge_name in todo:
        judge_bank(cfg, judge_name, llm=llm, shard=args.shard, num_shards=args.num_shards)


if __name__ == "__main__":
    main()
