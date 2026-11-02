from __future__ import annotations

import argparse

from errverif.banks import bank_shard_path, generate_bank, reduce_bank_shards
from errverif.config import parse_config_cli
from errverif.data import build_task_set, max_prompt_tokens


def main():
    cfg, argv = parse_config_cli()
    ap = argparse.ArgumentParser()
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--shard", type=int, default=None)  # one prompt shard, e.g. one per GPU
    ap.add_argument("--reduce", action="store_true")    # merge the shards into the bank
    args = ap.parse_args(argv)

    if args.reduce:
        reduce_bank_shards(cfg, args.num_shards)
        return
    # a resubmitted job only redoes the shards that are missing
    if args.shard is not None and bank_shard_path(cfg, args.shard, args.num_shards).exists():
        print(f"shard {args.shard}/{args.num_shards} already on disk, skipped")
        return

    print(f"experiment={cfg.experiment}, "
          f"model={cfg.model_id}, "
          f"max_tokens={cfg.max_completion_tokens}, "
          f"bank={cfg.bank_prompts}x{cfg.bank_samples}"
          + (f", shard={args.shard}/{args.num_shards}" if args.shard is not None else ""))

    task = build_task_set(cfg.bank_prompts, cfg.bank_seed, cfg)

    # size the vLLM context to the real prompts + completion budget
    max_len = max_prompt_tokens(cfg, task.prompts) + cfg.max_completion_tokens + 16

    from vllm import LLM                                # only generation needs vLLM and a GPU
    llm = LLM(model=cfg.model_id, revision=cfg.model_revision, dtype="bfloat16",
              seed=cfg.vllm_seed, max_model_len=max_len)
    generate_bank(task, cfg, llm=llm, shard=args.shard, num_shards=args.num_shards)


if __name__ == "__main__":
    main()
