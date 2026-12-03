from __future__ import annotations

import argparse
import hashlib
import json
import os
from dataclasses import fields
from math import exp
from pathlib import Path

import numpy as np
import torch
from tqdm.auto import tqdm

from errverif.banks import bank_paths, load_bank_correct, load_bank_rows
from errverif.config import ExperimentConfig, parse_config_cli
from errverif.gram import K_PER_LAYER, ROW_META_KEYS, SketchKernel, load_kernel_artifact, sketch_path
from errverif.judge import load_judge_verifier
from errverif.paths import artifact_dir, experiment_slug
from errverif import sim


# kernel onto the GPU as many blocks as fit stay resident.
def _place(G, dev):
    if dev.type != "cuda":
        return G.to(dev)
    free = torch.cuda.mem_get_info(dev)[0]
    tot = G.nbytes
    if tot < 0.85 * free:
        print(f"  kernel {tot / 2**30:.1f} GiB, {free / 2**30:.1f} GiB free on {dev}: fully resident")
        return G.to(dev)
    budget = int(0.80 * free)          # headroom for the activations the matvec itself allocates
    blocks, used = [], 0
    for b in G.blocks:
        nb = b.numel() * b.element_size()
        if used + nb <= budget:
            blocks.append(b.to(dev))
            used += nb
        else:
            blocks.append(b.pin_memory() if not b.is_pinned() else b)
    n_res = sum(1 for b in blocks if b.is_cuda)
    print(f"  kernel {tot / 2**30:.1f} GiB, {free / 2**30:.1f} GiB free on {dev}: "
          f"{n_res}/{len(blocks)} block(s) resident ({used / 2**30:.1f} GiB), "
          f"{len(blocks) - n_res} streamed ({(tot - used) / 2**30:.1f} GiB/pass)")
    return SketchKernel(blocks)


def _group_ids(prompt_idx):
    """Contiguous group id (0..n_groups-1) per row -- one group per prompt, in first-seen order."""
    keys = prompt_idx.tolist()
    uniq = {k: i for i, k in enumerate(dict.fromkeys(keys))}
    gid = torch.tensor([uniq[k] for k in keys], dtype=torch.long)
    return gid, len(uniq)


# where a run is written. Everything that changes the result is in the name, so a run already on disk
# is skipped: simulate_pred_<slug>[_bank<P>x<m>]_N<rows>[_p<P>m<m>f<fold>s0]_<mode>_eta<eta>_v<hash>.json
def _sim_path(cfg, *, mode, covered_rows, verifiers, fold=None) -> Path:
    default = {f.name: f.default for f in fields(ExperimentConfig)}
    name = f"simulate_pred_{experiment_slug(cfg)}"
    if (cfg.bank_prompts, cfg.bank_samples) != (default["bank_prompts"], default["bank_samples"]):
        name += f"_bank{cfg.bank_prompts}x{cfg.bank_samples}"
    name += f"_N{covered_rows}"
    if fold is not None:                                 # (P, m, fold) of a prompt fold
        P, m, f = fold
        name += f"_p{P}m{m}f{f}s0"
    vhash = hashlib.sha1(",".join(sorted(verifiers)).encode()).hexdigest()[:6]
    return artifact_dir(cfg, "sim") / f"{name}_{mode}_eta{cfg.train_learning_rate:g}_v{vhash}.json"


# name -> (N,) bool hit vector over the kernel's rows, which is also the reward. judge:<atom> is the
# judge at tau = 0.5, judge:<atom>@<tau> the same graded atom at another threshold
def _resolve_hits(names, d, bank_path, cfg):
    bad = [n for n in names if not n.startswith("judge:")]
    if bad:
        raise SystemExit(f"only judge:<atom>[@tau] verifiers can be simulated, got {bad}")
    bank = load_bank_rows(bank_path)
    sub = [bank[int(i)] for i in d["row_index"]]
    print(f"  building {len(names)} hit-vector(s) from {os.path.basename(bank_path)}")
    hitvec = {}
    for n in tqdm(names, unit="verifier", dynamic_ncols=True):     # one judge's lookup at a time
        atom, _, tau = n.split(":", 1)[1].partition("@")
        accept = load_judge_verifier(cfg, atom, float(tau) if tau else 0.5)
        hitvec[n] = torch.tensor([accept(r["prompt"], r["completion"]) for r in sub])
    return hitvec


# the kernel cut to prompts fold*P .. (fold+1)*P-1 with all their completions, and the rows it kept
def _prompt_fold(d, P, fold):
    gid, ng = _group_ids(d["prompt_idx"])
    rows, _ = sim._group_rows(gid, ng)                    # (ng, m) bank rows per prompt
    sel = rows[fold * P:(fold + 1) * P].reshape(-1)
    d2 = dict(d)
    d2["sketch_blocks"] = [torch.cat(d["sketch_blocks"])[sel]]          # Z[sel]
    for k in ROW_META_KEYS:
        if torch.is_tensor(d.get(k)):
            d2[k] = d[k][sel]
    return d2, sel


# one bank (the whole kernel, or one prompt fold (P, f)): simulate every verifier in one matmul, write the run
def _simulate_one(cfg, gram, d_full, hitvec_full, dev, *, m, fold=None, keep=()):
    grad_clip, eta, steps = cfg.train_max_grad_norm, cfg.train_learning_rate, cfg.train_max_steps
    mode = "dr_grpo" + (f"_gc{grad_clip:g}" if grad_clip else "")   # the loss tag
    P, f = fold if fold is not None else (None, None)
    dest = _sim_path(cfg, mode=mode, verifiers=list(hitvec_full), fold=(P, m, f) if fold else None,
                     covered_rows=P * m if fold else len(d_full["row_index"]))
    policy = dest.parent / "policy" / dest.with_suffix(".policy.npz").name      # --keep-policy's output, in policy/
    if dest.exists() and (not keep or policy.exists()):
        print(f"  skip, already on disk: {dest.name}")
        return
    if fold:
        d, sel = _prompt_fold(d_full, P, f)
        print(f"prompt fold {f}: {P} prompts x {m} completions = {P * m} rows")
    else:
        d, sel = d_full, None

    G = SketchKernel(d["sketch_blocks"]).to(torch.float32)
    correct = d["correct"].float()
    gid, ng = _group_ids(d["prompt_idx"])
    # sliced, not rebuilt: the hits are per row and the fold is a row selection
    hitvec = {nm: h if sel is None else h[sel] for nm, h in hitvec_full.items()}
    names = list(hitvec)
    R = torch.stack([hitvec[nm].float() for nm in names], dim=1)   # (N, V): the judge's accept
    
    # share of prompts with >= 1 false positive in the bank (low = support-capped rho)
    cov = {nm: float(d["prompt_idx"][hitvec[nm] & (correct < 0.5)].unique().numel()) / ng
           for nm in names}

    print(f"sim Dr. GRPO, kernel=plain(SGD) | N={G.shape[0]} groups={ng} eta={eta:g} steps={steps}")
    K = _place(G, dev)
    hdr = (f"{'verifier':<20}{'rho0':>7}{'rhoEnd':>8}{'oracleEnd':>10}"
           f"{'entEnd':>8}{'pplEnd':>8}{'gramCov':>9}")
    print(hdr)
    print("-" * len(hdr))
    tb = sim.simulate(K, R.to(dev), correct.to(dev), gid.to(dev), ng, eta, steps,   # all verifiers, 
                      grad_clip=grad_clip, num_generations=cfg.train_num_generations,
                      max_completion_length=float(cfg.max_completion_tokens), keep=frozenset(keep))
    trajectories = {}                             # verifier -> {"seeds": {"0": series}}
    for vi, nm in enumerate(names):               # slice each verifier out of the (steps, V) arrays
        ser = {k: [row[vi] for row in tb[k]] for k in sim.METRICS}
        trajectories[nm] = {"seeds": {"0": ser}}
        print(f"{nm:<20}{ser['rho'][0]:>7.3f}{ser['rho'][-1]:>8.3f}{ser['oracle'][-1]:>10.3f}"
              f"{ser['ent'][-1]:>8.2f}{exp(ser['ent'][-1]):>8.2f}{cov[nm]:>9.2f}")

    # the settings the analyses read, then the trajectories
    meta = {"mode": mode, "eta": eta, "steps": steps, "num_generations": cfg.train_num_generations,
            "max_completion_length": float(cfg.max_completion_tokens), "bank_samples": cfg.bank_samples,
            "covered_rows": G.shape[0], "sketch_k": d.get("metadata", {}).get("k_per_layer"),
            "grad_clip": grad_clip, "gram": os.path.basename(gram)}
    if not dest.exists():
        with open(dest, "w") as fh:
            json.dump({**meta, "trajectories": trajectories}, fh)
        print(f"wrote {dest}")

    # the log-policy over each prompt's completions at the kept steps, with what the bank says of them
    if keep:
        rows, _ = sim._group_rows(gid, ng)
        policy.parent.mkdir(exist_ok=True)
        np.save(policy.with_suffix(".npy"), torch.stack(tb["policy"]).numpy())    # (steps, P, m, V)
        np.savez(policy, steps=np.array(sorted(set(keep))), verifiers=np.array(names),
                 bank_row=d["row_index"][rows].numpy(), correct=correct[rows].bool().numpy(),
                 accept=R[rows].bool().numpy())
        print(f"wrote {policy.with_suffix('.npy').name} and {policy.name}")


def main():
    cfg, argv = parse_config_cli()
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")                       
    ap.add_argument("--gram", default=None)                          # default: the bank's k=K_PER_LAYER sketch
    ap.add_argument("--verifiers", "-v", nargs="+", metavar="NAME")  # default: sim_verifiers.txt (i.e. all verifiers)

    # simulate every disjoint fold of P prompts instead of the whole bank
    ap.add_argument("--n-prompts", type=int, nargs="+", default=None, metavar="P")

    # also save the log-policy over the bank at these steps (whole bank only)
    ap.add_argument("--keep-policy", type=int, nargs="+", default=(), metavar="STEP")

    args = ap.parse_args(argv)
    if args.keep_policy and (args.n_prompts or max(args.keep_policy) >= cfg.train_max_steps):
        raise SystemExit(f"--keep-policy: whole bank only, steps below {cfg.train_max_steps}")

    gram = args.gram or str(sketch_path(cfg, K_PER_LAYER))           # default file path for this gram
    bank_jsonl, _ = bank_paths(cfg)                                  # get bank jsonl path

    missing = [str(p) for p in (gram, bank_jsonl) if not os.path.exists(p)]
    if missing:
        raise SystemExit(f"not found: {', '.join(missing)}")

    print(f"gram: {gram}")

    # load only once
    d_full = load_kernel_artifact(gram) # shard manifest or whole sketch
    col = load_bank_correct(bank_jsonl) # labels only
    fresh = torch.tensor([bool(col[int(i)]) for i in d_full["row_index"]])
    n_stale = int((fresh != d_full["correct"].bool()).sum())

    if n_stale:
        print(f"correct: {n_stale} row(s) differ from the kernel artifact -- using the bank "
              f"({bank_jsonl.name}). Artifact was built under a different oracle")
    d_full["correct"] = fresh # use the labels from the bank file 

    names = args.verifiers or Path("sim_verifiers.txt").read_text().split()
    # resolved on the whole bank, then sliced per fold: a row's hit does not depend on the others
    hitvec_full = _resolve_hits(names, d_full, str(bank_jsonl), cfg)
    print(f"simulating {len(hitvec_full)} verifier(s)")

    dev = torch.device(args.device)
    gid, ng = _group_ids(d_full["prompt_idx"])
    _, m = sim._group_rows(gid, ng)
    if not args.n_prompts:
        _simulate_one(cfg, gram, d_full, hitvec_full, dev, m=m, keep=args.keep_policy)
    for P in args.n_prompts or []:
        P = min(P, ng)
        for f in range(ng // P):                          # every disjoint fold of P prompts
            _simulate_one(cfg, gram, d_full, hitvec_full, dev, m=m, fold=(P, f))


if __name__ == "__main__":
    main()
