"""Simulate each run's verifier on the theta_0 kernel and on every run's theta_300 kernel, over the
first 128 prompts x 256 completions of the bank (rows 0..32767). Writes results/simulations.json.
The 512-completion bank stores its two 256-completion halves one after the other, so its rows 0..32767 are the kernel's rows.

    python ablations/gram_drift/drift.py --config math_qwen25_7b_sgd_drgrpo --device cuda
"""

import argparse
import importlib.util
import json
from pathlib import Path

import torch

from errverif import sim
from errverif.banks import bank_paths, load_bank_correct
from errverif.config import parse_config_cli
from errverif.gram import SketchKernel

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
GRAMS = ROOT / "artifacts" / "grams"                                  # theta_0
GRAMS_T = ROOT / "artifacts" / "ablations" / "gram_drift" / "grams"   # theta_300 (build.sbatch)
STEM = "qwen2_5_7b_math_tok4096_tmp1_tp1_ct0_pt65a959_p1024m256s43"
N_ROWS = 32768

_spec = importlib.util.spec_from_file_location("sim04", ROOT / "scripts" / "04_simulate.py")
sim04 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sim04)


def load_rows(grams: Path, tag: str) -> dict:
    # shards 0-3 of the 32-shard build are the first 128 prompts
    parts = [torch.load(grams / f"{STEM}{tag}_k2048_sketchZ{s}of32.pt", weights_only=False, mmap=True)
             for s in range(4)]
    row_index = torch.cat([p["row_index"] for p in parts])
    assert torch.equal(row_index, torch.arange(N_ROWS)), tag
    return {"Z": torch.cat([p["sketch_z"] for p in parts]).float(), "row_index": row_index,
            "prompt_idx": torch.cat([p["prompt_idx"] for p in parts])}


def main():
    cfg, argv = parse_config_cli()
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    dev = torch.device(ap.parse_args(argv).device)

    runs = [line.split() for line in (HERE / "verifiers.txt").read_text().splitlines() if line.strip()]
    names = [run.replace("judge-", "judge:", 1) for run, _ in runs]
    base = load_rows(GRAMS, "")
    bank_jsonl, _ = bank_paths(cfg)
    col = load_bank_correct(bank_jsonl)
    correct = torch.tensor([bool(col[i]) for i in range(N_ROWS)])
    d = {"row_index": base["row_index"], "prompt_idx": base["prompt_idx"], "correct": correct}
    hitvec = sim04._resolve_hits(names, d, str(bank_jsonl), cfg)
    R = torch.stack([hitvec[n].float() for n in names], dim=1).to(dev)
    gid, ng = sim04._group_ids(d["prompt_idx"])
    kw = dict(grad_clip=cfg.train_max_grad_norm, num_generations=cfg.train_num_generations,
              max_completion_length=float(cfg.max_completion_tokens))
    pos = (correct.float().to(dev), gid.to(dev), ng, cfg.train_learning_rate, cfg.train_max_steps)

    def simulate(Z):
        tb = sim.simulate(SketchKernel(Z.to(dev)), R, *pos, **kw)
        return {n: {k: [row[i] for row in tb[k]] for k in sim.METRICS} for i, n in enumerate(names)}

    kernels = {"theta0": simulate(base["Z"])}
    for _, slug in runs:
        kernels[slug] = simulate(load_rows(GRAMS_T, f"_t300_{slug}")["Z"])
        print(f"simulated on the theta_300 kernel of {slug}")
    out = HERE / "results" / "simulations.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"settings": {"verifiers": names, "rows": N_ROWS, "prompts": ng,
                                            "eta": cfg.train_learning_rate, "steps": cfg.train_max_steps,
                                            **kw},
                               "kernels": kernels}, indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
