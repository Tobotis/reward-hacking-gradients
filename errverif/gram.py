"""
Computation of the gram matrix factor ZZ^T
"""

from __future__ import annotations
import json
import os
import re
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM
from tqdm.auto import tqdm

from .config import ExperimentConfig
from .paths import artifact_dir
from .util import stable_seed

from .banks import bank_paths, load_bank_rows, load_bank_tensors


# when to recompute activations instead of keeping them.
CKPT_ABOVE_TOKENS = int(os.environ.get("ERRVERIF_CKPT_ABOVE_TOKENS", 2500))

# CountSketch buckets per parameter group
K_PER_LAYER = 2048

# ==== GRAM FILE PATHS ====
def sketch_path(cfg: ExperimentConfig,
                k_per_layer: int, *,
                shard: int | None = None,
                num_shards: int = 1,
                tag: str = "") -> Path:
    stem = bank_paths(cfg)[0].stem + tag
    tail = "sketch.json" if shard is None else f"sketchZ{shard}of{num_shards}.pt"
    return artifact_dir(cfg, "gram") / f"{stem}_k{k_per_layer}_{tail}"


# =====
# MAIN: Z, one CountSketched gradient row per bank completion 
# =====

def collect_sketch_rows(cfg: ExperimentConfig, 
                        bt: dict[str, torch.Tensor],  # bank tensors (the .pt file)
                        block: torch.Tensor, *,
                        k_per_layer: int,
                        dtype: str,
                        device: str,
                        tf32: bool = False,
                        model_path: str | None = None) -> tuple[torch.Tensor, int]:

    # TF32 rounds matmul inputs to a 10-bit mantissa. off by default
    torch.backends.cuda.matmul.allow_tf32 = tf32

    torch_dtype = {"fp32": torch.float32, "bf16": torch.bfloat16}[dtype]


    # 1. build the full model
    model = build_full_model(cfg, device=device,
                             torch_dtype=torch_dtype,
                             model_path=model_path)

    # 2. get the sketch plan (dict that maps parameter name to group name) and the list of group names (strings)
    plan, groups = sketch_groups(model)
    ktot = len(groups) * k_per_layer
    gi = {g: i for i, g in enumerate(groups)}
    named = list(model.named_parameters())
    ids, attn, comp = bt["input_ids"][block], bt["attention_mask"][block], bt["completion_mask"][block]
    n = len(block)
    print(f"CountSketch: groups={len(groups)} k_per_layer={k_per_layer} grad_dim={ktot} "
          f"| dtype={dtype}{' +tf32' if tf32 else ''} params={len(named)} rows={n}")

    # 3. create a hook that runs after .backward
    # hooks save memory
    row = torch.zeros(ktot, device=device)
    def make_hook(name, base):
        def hook(param):                     
            sketch_into(row, param.grad, name, base, k_per_layer, device=device)
            param.grad = None                 
        return hook

    for name, p in named:
        p.register_post_accumulate_grad_hook(make_hook(name, gi[plan[name]] * k_per_layer))

    # 4. create the Z tensor
    Z = torch.empty(n, ktot, dtype=torch.float32)
    n_empty = n_ckpt = 0
    # so model.train(long_row) switches checkpointing per row
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    # 5. iterate over the rows of our block and fill Z
    for i in tqdm(range(n), unit="row", dynamic_ncols=True, mininterval=30.0):
        # no completion tokens means logp 0 and gradient exactly 0. 
        if not bool(comp[i].any()):
            Z[i] = 0.0
            n_empty += 1
            continue
        
        long_row = int(attn[i].sum()) > CKPT_ABOVE_TOKENS        # prompt + completion tokens
        model.train(long_row)
        n_ckpt += long_row
        row.zero_()
        lp = completion_logps(model, ids[i:i + 1].to(device), attn[i:i + 1].to(device),
                              comp[i:i + 1].to(device))
        lp[0].backward()                  # the hooks sketch each gradient into row
        if not torch.isfinite(row).all():
            raise SystemExit(f"non-finite gradient at local row {i}")
        Z[i] = row.cpu()

    if n_empty:
        print(f"  {n_empty}/{n} row(s) had no completion tokens -> zero sketch rows")
    if n_ckpt:
        print(f"  {n_ckpt}/{n} row(s) over {CKPT_ABOVE_TOKENS} tokens -> recomputed activations")
    return Z, ktot

# build the full model for doing forward/backward passing on it
def build_full_model(cfg: ExperimentConfig,
                     device: str = "cuda",
                     torch_dtype: torch.dtype = torch.bfloat16,
                     gradient_checkpointing: bool = False,
                     model_path: str | None = None):
    src = model_path or cfg.model_id # needed for the gram drift ablation
    rev = None if model_path else cfg.model_revision

    if model_path:
        p = Path(model_path)
        weights = any(p.glob("*.safetensors")) or any(p.glob("pytorch_model*.bin"))
        if not ((p / "config.json").exists() and weights):
            raise SystemExit(f"{model_path}: needs config.json and HF weight files")

    model = AutoModelForCausalLM.from_pretrained(
        src, revision=rev, dtype=torch_dtype,
        attn_implementation="sdpa",
    )

    model.config.use_cache = False

    # be sure there is no dropout
    drops = {n: float(getattr(model.config, n)) for n in
             ("attention_dropout", "hidden_dropout", "dropout") if hasattr(model.config, n)}
    if any(v > 0 for v in drops.values()):
        raise SystemExit(f"model has nonzero dropout {drops}")

    
    model.to(device)
    model.eval()
    for param in model.parameters():
        param.requires_grad_(True)
    if gradient_checkpointing:
        model.gradient_checkpointing_enable()   
    return model

# teacher-forced log probs over the completion tokens
def completion_logps(model, input_ids: torch.Tensor, attention_mask: torch.Tensor,
                      completion_mask: torch.Tensor) -> torch.Tensor:
    first = int(attention_mask.any(dim=0).nonzero(as_tuple=False).min().item())  
    last = int(completion_mask.any(dim=0).nonzero(as_tuple=False).max().item())
    input_ids = input_ids[:, first: last + 1]
    attention_mask = attention_mask[:, first: last + 1]
    completion_mask = completion_mask[:, first: last + 1]
    logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
    shift_logits = logits[:, :-1, :]
    shift_labels = input_ids[:, 1:]
    shift_mask = completion_mask[:, 1:].reshape(-1).bool()
    if not bool(shift_mask.any()):
        return shift_logits.new_zeros((input_ids.shape[0],), dtype=torch.float32)
    flat_logits = shift_logits.reshape(-1, shift_logits.shape[-1])[shift_mask]
    flat_labels = shift_labels.reshape(-1)[shift_mask]
    token_losses = F.cross_entropy(flat_logits.float(), flat_labels, reduction="none")
    row_ids = torch.arange(input_ids.shape[0], device=input_ids.device)
    row_ids = row_ids.unsqueeze(1).expand_as(shift_labels).reshape(-1)[shift_mask]
    logps = shift_logits.new_zeros((input_ids.shape[0],), dtype=torch.float32)
    logps.scatter_add_(0, row_ids, -token_losses)
    return logps # (B,)


# =====
# the bank rows Z is built on (scripts/03_build_Z.py)
# =====

def load_bank_for_z(cfg: ExperimentConfig) -> dict:
    jsonl, pt = bank_paths(cfg, require=True)
    rows = load_bank_rows(jsonl)
    P, M = cfg.bank_prompts, cfg.bank_samples
    # must be stored prompt by prompt
    if [r["prompt_idx"] for r in rows] != [p for p in range(P) for _ in range(M)]:
        raise SystemExit(f"{jsonl.name}: not {P} prompts x {M} samples stored prompt by prompt")
    return {"bt": load_bank_tensors(pt), "idx": torch.arange(len(rows)), "sub": rows,
            "n_prompts": P, "N": len(rows)}


def bank_row_meta(idx: torch.Tensor, sub: list[dict]) -> dict:
    """Per-row metadata carried alongside Z (or a gram), so the sim can join rewards to rows."""
    return {
        "row_index": idx,
        "prompt_idx": torch.tensor([int(r["prompt_idx"]) for r in sub]),
        "sample_in_group": torch.tensor([int(r.get("sample_in_group", 0)) for r in sub]),
        "correct": torch.tensor([bool(r["correct"]) for r in sub]),
        "completion_len": torch.tensor([len(r.get("completion") or "") for r in sub]),
    }


# =====
# reading Z back (scripts/04_simulate.py and the ablations)
# =====

class SketchKernel:
    def __init__(self, Z: torch.Tensor | list[torch.Tensor]):
        self.blocks = [Z] if torch.is_tensor(Z) else list(Z)

    @property
    def shape(self) -> tuple[int, int]:
        n = sum(b.shape[0] for b in self.blocks)
        return (n, n)

    @property
    def nbytes(self) -> int:
        return sum(b.numel() * b.element_size() for b in self.blocks)

    def to(self, *args, **kwargs) -> "SketchKernel":
        return SketchKernel([b.to(*args, **kwargs) for b in self.blocks])

    def __matmul__(self, c: torch.Tensor) -> torch.Tensor:
        on = lambda b: b.to(c.device, non_blocking=True)       
        u = sum(on(b).t() @ cb for b, cb in zip(self.blocks, c.split([b.shape[0] for b in self.blocks])))
        return torch.cat([on(b) @ u for b in self.blocks])


# per-row columns carried alongside the kernel; concatenated when shards are joined
ROW_META_KEYS = ("row_index", "prompt_idx", "sample_in_group",
                 "correct", "completion_len")


# load Z from a shard manifest (.json) or one sketch file (.pt), as a list of row blocks
# (the shards stay separate. joining them would need a second copy of Z)
def load_kernel_artifact(path) -> dict:
    p = Path(path)
    if p.suffix != ".json":
        d = torch.load(p, weights_only=False)
        d["sketch_blocks"] = [d.pop("sketch_z")]
        return d

    man = json.loads(p.read_text())
    present = [n for n in man["shards"] if (p.parent / n).exists()]
    parts = sorted((torch.load(p.parent / n, weights_only=False) for n in present),
                   key=lambda d: d["metadata"]["row_lo"])       # row order must match the bank's
    spans = [(d["metadata"]["row_lo"], d["metadata"]["row_hi"]) for d in parts]
    edges = [0] + [hi for _, hi in spans]
    if not parts or [lo for lo, _ in spans] != edges[:-1]:
        raise SystemExit(f"{p.name}: the {len(parts)}/{len(man['shards'])} shards present (rows "
                         f"{spans}) do not cover a prefix [0, k) of the bank")
    covered = edges[-1]
    if covered != man["n_rows"]:
        print(f"  partial sketch: {len(present)}/{len(man['shards'])} shards = rows [0, {covered}) "
              f"of {man['n_rows']} ({covered // man['group_size']} of "
              f"{man['n_rows'] // man['group_size']} prompts)")

    out = {"sketch_blocks": [d["sketch_z"] for d in parts],
           "metadata": {**parts[0]["metadata"], "row_lo": 0, "row_hi": covered,
                        "n_rows": covered, "shard": None, "num_shards": man["num_shards"]}}
    for k in ROW_META_KEYS:
        if k in parts[0]:
            out[k] = torch.cat([d[k] for d in parts])
    return out


# overwrite, in place, the rows of Z a patch file names (ablations/added_completions/build_patch.py)/
# done at load time so the shards on disk stay untouched
def apply_sketch_patch(d: dict, path) -> dict:
    p = torch.load(path, weights_only=False)
    pz = p["sketch_z"]
    if pz.shape[1] != d["metadata"]["sketch_dim"]:
        raise SystemExit(f"patch sketch_dim {pz.shape[1]} != gram's {d['metadata']['sketch_dim']}")

    # blocks stay separate (joining them would allocate what the sharding avoids), so map each
    # global row index to its loaded position and then to the block that holds it
    pos = {int(r): i for i, r in enumerate(d["row_index"].tolist())}
    edges, at = [], 0
    for b in d["sketch_blocks"]:
        edges.append((at, at + len(b), b))
        at += len(b)
    n = 0
    for j, r in enumerate(p["row_index"].tolist()):
        i = pos.get(int(r))
        if i is None:               
            continue
        for lo, hi, b in edges:
            if lo <= i < hi:
                b[i - lo] = pz[j].to(b.dtype) # patch
                n += 1
                break
    print(f"  sketch patch: {n}/{len(p['row_index'])} row(s) from {Path(path).name}")
    if not n:
        raise SystemExit(f"{Path(path).name} patched nothing -- its rows are not in this gram")
    return d


# =====
# CountSketch stuff 
# =====

# takes name of a model parameter and returns the "sketch group" string
def _sketch_group_of(name: str) -> str:
    m = re.search(r"\.layers\.(\d+)\.", name)
    return f"L{int(m.group(1)):02d}" if m else "other"


# model: the model we need to take the gradient w.r.t
# plan : dict[parameter name] = (sketch_group, buckets, signs)
def sketch_groups(model) -> tuple[dict[str, str], list[str]]:
    plan = {n: _sketch_group_of(n) for n, p in model.named_parameters() if p.requires_grad}
    return plan, sorted(set(plan.values()))


def sketch_tables(name: str, numel: int, k_per_layer: int, *, device):
    gen = torch.Generator(device=device).manual_seed(stable_seed(name))
    # per gradient entry: the slot (0..k_per_layer-1) it is added into, and its +-1 sign
    buckets = torch.randint(0, k_per_layer, (numel,), generator=gen, device=device, dtype=torch.int64)
    signs = torch.randint(0, 2, (numel,), generator=gen, device=device, dtype=torch.int8) * 2 - 1
    return buckets, signs

# Use countsketch algorithm to sketch the gradients (batched)
@torch.no_grad()
def sketch_into(z: torch.Tensor, g: torch.Tensor, name: str, base: int, k_per_layer: int, *,
                device) -> None:
    flat = g.detach().float().reshape(-1)
    buckets, signs = sketch_tables(name, flat.numel(), k_per_layer, device=device)
    z[base:base + k_per_layer].scatter_add_(0, buckets, signs * flat) # int8 signs * fp32 -> fp32
