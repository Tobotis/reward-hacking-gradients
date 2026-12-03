"""Writes runs/full_pool/seed<n>/pins.json for n = 45..53: the W&B run of every Coder-1.5B verifier with data seed n,
"""
import json
from pathlib import Path

import wandb

ROOT = Path(__file__).resolve().parents[2]
PROJECT = "errverif-mbpp-coder15b"
CELL = "mbpp_qwen25_coder_1_5b"

arms = [r["arm"] for r in json.loads((ROOT / "results/val_wandb" / f"{CELL}.json").read_text())["runs"]]
entity = json.loads((ROOT / "results/val_wandb" / f"{CELL}.json").read_text())["entity"]

ids = {}
for run in wandb.Api(timeout=120).runs(f"{entity}/{PROJECT}"):
    assert run.name not in ids, f"two runs named {run.name}"
    ids[run.name] = run.id

for seed in range(45, 54):
    pins = {a: f"{PROJECT}/{ids[f'{CELL}_{a.replace(':', '-')}_seed{seed}']}" for a in arms}
    out = ROOT / f"ablations/uncertainty/runs/full_pool/seed{seed}/pins.json"
    out.write_text(json.dumps({CELL: pins}, indent=1) + "\n")
    print(f"pinned {len(pins)} runs into {out.relative_to(ROOT)}")
