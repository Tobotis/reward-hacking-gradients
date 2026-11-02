"""Simulate every run's verifier on the unpatched bank and on the run's own patched bank.

    python ablations/added_completions/simulate_patches.py --config math_qwen25_7b_sgd_drgrpo --device cuda

Writes simulations/<run>.json with the `baseline` and the `patched` trajectory (and the baseline of
every verifier as simulations/baseline.json, which later runs reuse).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path

import torch

from errverif import sim
from errverif.banks import bank_paths, load_bank_correct
from errverif.config import parse_config_cli
from errverif.gram import (K_PER_LAYER, SketchKernel, apply_sketch_patch, load_kernel_artifact,
                           sketch_path)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PATCHES = HERE / "patches"
SIMS = HERE / "simulations"
VERIFIERS = ROOT / "sim_verifiers.txt"

_spec = importlib.util.spec_from_file_location("sim04", ROOT / "scripts" / "04_simulate.py")
sim04 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sim04)


def patch_hits(hitvec, d, path):
    # the donors were only ever scored by the run's own verifier, so only it can be simulated
    p = torch.load(path, weights_only=False, mmap=True)
    if "hit" not in p:
        raise SystemExit(f"{Path(path).name} carries no `hit`, so its rows cannot be scored")
    name = p["metadata"]["verifier"]
    others = [n for n in hitvec if n != name]
    if others:
        raise SystemExit(f"{Path(path).name} only carries hits for {name}; "
                         f"cannot simulate {others} on it")
    pos = {int(r): i for i, r in enumerate(d["row_index"].tolist())}
    at = [(pos[int(r)], j) for j, r in enumerate(p["row_index"].tolist()) if int(r) in pos]
    h = hitvec[name].clone()
    h[torch.tensor([i for i, _ in at])] = p["hit"][torch.tensor([j for _, j in at])].to(h.dtype)
    hitvec[name] = h
    print(f"  patch hits: {len(at)} row(s) of {name} from {Path(path).name}")


def rewards_of(hitvec: dict) -> torch.Tensor:
    return torch.stack([h.float() for h in hitvec.values()], dim=1)


def write_json(path: Path, obj) -> None:
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj))
    os.replace(tmp, path)


def series(tb: dict, vi: int) -> dict:
    return {k: [row[vi] for row in tb[k]] for k in sim.METRICS}


def swap_in(d: dict, path: Path) -> list:
    p = torch.load(path, weights_only=False, mmap=True)
    pos = {int(r): i for i, r in enumerate(d["row_index"].tolist())}
    edges, at = [], 0
    for b in d["sketch_blocks"]:
        edges.append((at, at + len(b), b))
        at += len(b)
    idx = torch.tensor([pos[int(r)] for r in p["row_index"].tolist()])
    if not torch.equal(d["correct"][idx].bool(), p["correct"].bool()):
        raise SystemExit(f"{Path(path).name}: patch labels differ from the bank's on the replaced rows")
    saved = []
    for i in idx.tolist():
        for lo, hi, b in edges:
            if lo <= i < hi:
                saved.append((b, i - lo, b[i - lo].clone()))
                break
    apply_sketch_patch(d, path)
    return saved


def restore(saved: list) -> None:
    for b, i, row in saved:
        b[i] = row


def main():
    cfg, argv = parse_config_cli()
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--runs", nargs="*", default=None)
    args = ap.parse_args(argv)
    dev = torch.device(args.device)
    SIMS.mkdir(exist_ok=True)

    names = VERIFIERS.read_text().split()
    runs = args.runs or [v.replace(":", "-") for v in names]

    gram = sketch_path(cfg, K_PER_LAYER)
    if not gram.exists():
        raise SystemExit(f"no kernel manifest for this config's bank: {gram.name}")
    d = load_kernel_artifact(gram)
    n_rows = json.loads(gram.read_text())["n_rows"]
    if len(d["row_index"]) != n_rows:
        raise SystemExit(f"{gram.name}: only {len(d['row_index'])} of {n_rows} rows present")
    bank_jsonl, _ = bank_paths(cfg)
    col = load_bank_correct(bank_jsonl)
    d["correct"] = torch.tensor([bool(col[int(i)]) for i in d["row_index"]])
    hitvec = sim04._resolve_hits(names, d, str(bank_jsonl), cfg)
    if set(hitvec) != set(names):
        raise SystemExit(f"unresolved verifiers: {sorted(set(names) - set(hitvec))}")

    G = sim04._place(SketchKernel(d["sketch_blocks"]).to(torch.float32), dev)
    d["sketch_blocks"] = G.blocks
    correct = d["correct"].float()
    gid, ng = sim04._group_ids(d["prompt_idx"])
    kw = dict(grad_clip=cfg.train_max_grad_norm, num_generations=cfg.train_num_generations,
              max_completion_length=float(cfg.max_completion_tokens))
    eta, steps = cfg.train_learning_rate, cfg.train_max_steps
    settings = {"gram": gram.name, "eta": eta, "steps": steps, **kw}
    pos = (correct.to(dev), gid.to(dev), ng, eta, steps)

    base_path = SIMS / "baseline.json"
    if base_path.exists():
        cached = json.loads(base_path.read_text())
        if {k: cached["settings"].get(k) for k in settings} != json.loads(json.dumps(settings)):
            raise SystemExit(f"{base_path.name} was simulated with other settings; delete it")
        base = cached["trajectories"]
    else:
        print(f"baseline: {len(names)} verifier(s), N={G.shape[0]}")
        tb = sim.simulate(G, rewards_of(hitvec).to(dev), *pos, **kw)
        base = {nm: series(tb, vi) for vi, nm in enumerate(hitvec)}
        write_json(base_path, {"settings": settings, "trajectories": base})
        print(f"wrote {base_path.name}")

    k = d["metadata"]["k_per_layer"]
    for run in runs:
        out, patch = SIMS / f"{run}.json", PATCHES / f"{run}_k{k}.pt"
        if out.exists():
            continue
        if not patch.exists():
            print(f"[skip] {run}: no patch yet")
            continue
        try:
            verifier = torch.load(patch, weights_only=False, mmap=True)["metadata"]["verifier"]
        except Exception as e:
            print(f"[skip] {run}: patch not readable yet ({type(e).__name__})")
            continue
        if verifier.replace(":", "-") != run:
            raise SystemExit(f"{patch.name} is for {verifier}, not {run}")
        saved = swap_in(d, patch)
        try:
            hv = {verifier: hitvec[verifier]}
            patch_hits(hv, d, patch)
            tb = sim.simulate(G, rewards_of(hv).to(dev), *pos, **kw)
        finally:
            restore(saved)
        patched = series(tb, 0)
        write_json(out, {"run": run, "verifier": verifier, "patch": patch.name,
                         "settings": settings, "baseline": base[verifier], "patched": patched})
        print(f"[ok] {run}: rho {base[verifier]['rho'][-1]:.3f} -> {patched['rho'][-1]:.3f}, "
              f"oracle {base[verifier]['oracle'][-1]:.3f} -> {patched['oracle'][-1]:.3f}")


if __name__ == "__main__":
    main()
