from __future__ import annotations

import argparse
import json
import os

# before torch: the CUDA allocator reads this once, and long rows fragment its cache without it
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch  # noqa: E402

from errverif.config import parse_config_cli  # noqa: E402
from errverif.gram import (K_PER_LAYER, bank_row_meta, collect_sketch_rows, load_bank_for_z,  # noqa: E402
                           sketch_path)


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--k-per-layer", type=int, default=K_PER_LAYER)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--tf32", action="store_true")
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--model-path", default=None)         # a trained checkpoint instead of the config's model
    ap.add_argument("--tag", default="",help="suffix of filename")
    # the bank row of this bank's first row, when it is one half of a merged bank
    ap.add_argument("--row-offset", type=int, default=0)
    return ap.parse_args(argv)


# given a shard, return the row range
def shard_range(N: int, shard: int, num_shards: int, group_size: int) -> tuple[int, int]:
    n_groups = N // group_size
    lo = (shard * n_groups // num_shards) * group_size
    hi = ((shard + 1) * n_groups // num_shards) * group_size
    return lo, hi


def main():
    cfg, argv = parse_config_cli()
    args = parse_args(argv)

    if args.num_shards < 1 or not (0 <= args.shard < args.num_shards):
        raise SystemExit("bad sharding: need num_shards>=1 and 0<=shard<num_shards")
    if args.model_path and not args.tag:
        raise SystemExit("--model-path without --tag would overwrite the theta_0 sketch")

    # a resubmitted job only builds the shards that are missing
    out = sketch_path(cfg, args.k_per_layer, tag=args.tag, shard=args.shard, num_shards=args.num_shards)
    if out.exists():
        print(f"{out.name} already on disk, skipped")
        return

    sel = load_bank_for_z(cfg)                              # prompt by prompt, P x M rows
    N, n_prompts = sel["N"], sel["n_prompts"]
    m = N // n_prompts                                      # completions per prompt
    lo, hi = shard_range(N, args.shard, args.num_shards, m) # the range for which we should compute the
    if lo == hi:
        raise SystemExit(f"shard {args.shard} got 0 of {n_prompts} prompts -- "
                         f"--num-shards {args.num_shards} exceeds the prompt count")
    block = sel["idx"][lo:hi]
    print(f"bank sketch over {N} rows / {n_prompts} prompts x {m} completions "
          f"| shard {args.shard}/{args.num_shards} = rows [{lo}:{hi}) = {(hi - lo) // m} prompts")

    Z, ktot = collect_sketch_rows(cfg, sel["bt"], block, k_per_layer=args.k_per_layer,
                                  dtype="fp32", device=args.device, tf32=args.tf32,
                                  model_path=args.model_path)

    sub = sel["sub"][lo:hi]
    # row_index is what 04_simulate joins labels through, so it needs the SAME offset as row_lo.
    # Without it a resampled half carries the first half's indices and reads its labels.
    row_meta = bank_row_meta(sel["idx"][lo:hi] + args.row_offset, sub)
    meta = {"model_id": cfg.model_id, "model_revision": cfg.model_revision,
            "n_rows": N, "n_prompts": sel["n_prompts"], "dtype": "fp32", "tf32": args.tf32,
            "k_per_layer": args.k_per_layer,
            "sketch_dim": ktot, "row_lo": lo + args.row_offset, "row_hi": hi + args.row_offset,
            "group_size": m, "shard": args.shard, "num_shards": args.num_shards}

    # via a temporary file, so a job killed mid-save leaves no shard a resubmit would take as done
    tmp = out.with_name(out.name + ".tmp")
    torch.save({**row_meta, "sketch_z": Z, "metadata": meta}, tmp)
    os.replace(tmp, out)
    print(f"wrote {out}  (Z {hi - lo}x{ktot}, {Z.numel() * 4 / 2**30:.2f}GiB fp32)")


    mp = sketch_path(cfg, args.k_per_layer, tag=args.tag)
    tmp = mp.with_suffix(f".json.tmp{args.shard}")
    tmp.write_text(json.dumps({
        "n_rows": N, "n_prompts": sel["n_prompts"], "sketch_dim": ktot,
        "k_per_layer": args.k_per_layer, "num_shards": args.num_shards,
        "group_size": m,
        # tf32 changes the matmul numerics, so the artifact has to say which it used
        "dtype": "fp32", "tf32": args.tf32,
        "model_id": cfg.model_id, "model_revision": cfg.model_revision,
        "shards": [sketch_path(cfg, args.k_per_layer, tag=args.tag, shard=s, num_shards=args.num_shards).name
                   for s in range(args.num_shards)]}, indent=2))
    os.replace(tmp, mp)                                  # atomic on the same filesystem
    print(f"wrote {mp}")


if __name__ == "__main__":
    main()
