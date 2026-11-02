from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

import torch
from transformers import AutoTokenizer
from tqdm.auto import tqdm

from .config import ExperimentConfig
from .data import chat_template_kwargs, oracle_all, policy_prompt_ids, TaskSet
from .paths import experiment_slug
from .util import derive_seed


# ----------------------------------------------------------------------------
# Bank paths and IO
# ----------------------------------------------------------------------------
# take config and return the path to the bank's json and pt
def bank_paths(cfg: ExperimentConfig,*,require: bool = False) -> tuple[Path, Path]:
    cfg.banks_dir.mkdir(parents=True, exist_ok=True)

    # bank naming scheme... use the experiment slug and then bank parameters
    stem = (f"{experiment_slug(cfg)}_p{cfg.bank_prompts}m{cfg.bank_samples}s{cfg.bank_seed}"+(f"r{cfg.bank_resample}" if cfg.bank_resample else ""))

    jsonl, pt = cfg.banks_dir / f"{stem}.jsonl", cfg.banks_dir / f"{stem}.pt"

    if require and not (jsonl.exists() and pt.exists()):
        raise SystemExit(f"bank missing: {jsonl.name}\n"
                         f"generate it first:  python scripts/01_generate_banks.py")

    return jsonl, pt


# if we have multiple shards
def bank_shard_path(cfg: ExperimentConfig, shard: int, num_shards: int) -> Path:
    jsonl_path, _ = bank_paths(cfg)
    return jsonl_path.parent / f"{jsonl_path.stem}.genshard{shard}of{num_shards}.pt"

# load bank .json
@lru_cache(maxsize=2)
def load_bank_rows(jsonl_path: Path) -> list[dict]:
    with Path(jsonl_path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


# only load the correct column
def load_bank_correct(jsonl_path: Path) -> list[bool]:
    with Path(jsonl_path).open(encoding="utf-8") as f:
        return [json.loads(line)["correct"] for line in f]


# write bank .json -- the write counterpart of load_bank_rows
def _write_rows(jsonl_path: Path, rows: list[dict]) -> None:
    with jsonl_path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


# load bank .pt
def load_bank_tensors(tensor_path: Path) -> dict:
    # mmap: the Z build runs many shard processes against this same multi-GB file, and each only
    # needs its own row block. Without mmap every process materialises the whole thing (23 GB x 12
    # shards)
    return torch.load(tensor_path, weights_only=False, mmap=True)


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------
def generate_bank(task: TaskSet, 
                  cfg: ExperimentConfig, 
                  llm, *,
                  shard: int | None = None,
                  num_shards: int = 1) -> tuple[Path, Path] | Path:
 
    
    jsonl_path, tensor_path = bank_paths(cfg)
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_id, revision=cfg.model_revision)

    # round-robin so every shard gets a comparable spread of prompt lengths, if prompts are sorted by length
    idxs = list(range(len(task.prompts)))
    if shard is not None:
        idxs = idxs[shard::num_shards]

    # one SamplingParams per prompt, seeded by global index
    # bank_resample only moves the namespace, so resample 0 is bit-identical to before it existed
    ns = f"bank{cfg.bank_resample}" if cfg.bank_resample else "bank"
    from vllm import SamplingParams
    params = [SamplingParams(n=cfg.bank_samples,
                             temperature=cfg.sampling_temperature,
                             top_p=cfg.sampling_top_p,
                             max_tokens=cfg.max_completion_tokens,
                             seed=derive_seed(cfg.bank_seed, ns, str(i)))
              for i in idxs]

    # vLLM templates and tokenises, same as judge_bank
    convs = [[{"role": "user", "content": task.prompts[i]}] for i in idxs]
    outs = llm.chat(convs, params, **chat_template_kwargs(cfg))

    ####
    # sanity check if vLLM and verl tokenize exactly the same way
    # so the bank and the 
    want = policy_prompt_ids(task.prompts[idxs[0]], tokenizer, cfg)
    got = list(outs[0].prompt_token_ids)
    if got != want:
        raise SystemExit(
            f"vLLM tokenised the prompt to {len(got)} token(s), verl's apply_chat_template gives "
            f"{len(want)} tokens")
    print(f"prompt ids match verl ({len(want)} tokens, "
          f"chat_template={'model' if cfg.use_chat_template else 'neutral'})")

    #### 
    # score the completions and collect into rows, prompt_ids, completion_ids
    rows, prompt_ids, completion_ids = _collect_outputs(outs, idxs, task)

    if shard is not None:
        path = bank_shard_path(cfg, shard, num_shards)
        save_shard(path, rows, prompt_ids, completion_ids)
        print(f"shard {shard}/{num_shards}: {len(rows)} row(s) -> {path.name}")
        return path

    _write_rows(jsonl_path, rows)
    tensors = _pack_tensors(prompt_ids, completion_ids, tokenizer)
    torch.save(tensors, tensor_path)
    return jsonl_path, tensor_path

# score every completion and collect into rows, prompt_ids, completion_ids
def _collect_outputs(outs, prompt_idxs: list[int], task):
    # this is the main format we store the bank as:
    # one row per (prompt sample), prompt_ids and completion_ids are the tokenized versions for teacher-forced evaluation
    rows: list[dict] = []
    prompt_ids: list[list[int]] = []
    completion_ids: list[list[int]] = []

    for prompt_idx, req_out in zip(prompt_idxs, tqdm(outs, desc="collecting", unit="request"), strict=True):

        gold = task.golds[prompt_idx]
        p_ids = list(req_out.prompt_token_ids)
        for sample_in_group, output in enumerate(req_out.outputs):
            rows.append({
                "sample_idx": len(rows),
                "prompt_idx": prompt_idx,
                "sample_in_group": sample_in_group,
                "prompt": task.prompts[prompt_idx],
                "question": task.questions[prompt_idx],   
                "completion": output.text,
                "correct": False,                     # filled below, in place, to keep field order
                "expected_answer": gold,
            })
            prompt_ids.append(p_ids)
            completion_ids.append(list(output.token_ids))

    # ORACLE GRADING OF BANK
    print(f"grading {len(rows)} completion(s)...", flush=True)
    for r, correct in zip(rows, oracle_all(task.data_source, [r["completion"] for r in rows],
                                           [r["expected_answer"] for r in rows]), strict=True):
        r["correct"] = correct

    n_correct = sum(r["correct"] for r in rows)
    n = len(rows)
    print(f"correct: {n_correct}/{n} ({n_correct / max(n, 1):.2%})")
    return rows, prompt_ids, completion_ids


# write one generation shard via a temporary file, so a job killed mid-save leaves no shard that a
# resubmit would take as done
def save_shard(path: Path, rows, prompt_ids, completion_ids) -> None:
    tmp = path.with_name(path.name + ".tmp")
    torch.save({"rows": rows, "prompt_ids": prompt_ids, "completion_ids": completion_ids}, tmp)
    os.replace(tmp, path)


# reduce the data from multiple shards (rows into one)
def reduce_bank_shards(cfg: ExperimentConfig, num_shards: int) -> tuple[Path, Path]:
    missing = [i for i in range(num_shards) if not bank_shard_path(cfg, i, num_shards).exists()]
    if missing:
        raise SystemExit(f"missing generation shard(s) {missing} of {num_shards}")

    # collect the .pt files of the shards
    rows: list[dict] = []
    prompt_ids: list[list[int]] = []
    completion_ids: list[list[int]] = []
    for i in range(num_shards):
        part = torch.load(bank_shard_path(cfg, i, num_shards), weights_only=False)
        rows += part["rows"]
        prompt_ids += part["prompt_ids"]
        completion_ids += part["completion_ids"]

    # 1) sort by canonical order
    order = sorted(range(len(rows)), key=lambda k: (rows[k]["prompt_idx"], rows[k]["sample_in_group"]))
    rows = [rows[k] for k in order]
    prompt_ids = [prompt_ids[k] for k in order]
    completion_ids = [completion_ids[k] for k in order]

    # 2) reindex
    for new_idx, r in enumerate(rows):
        r["sample_idx"] = new_idx

    # 3) check the number of rows
    n_prompts, n_samples = cfg.bank_prompts, cfg.bank_samples
    if len(rows) != n_prompts * n_samples:
        raise SystemExit(f"reduced {len(rows)} row(s), expected "
                         f"{n_prompts} prompts x {n_samples} samples = {n_prompts * n_samples}")

    # write the merged jsonl
    jsonl_path, tensor_path = bank_paths(cfg)
    _write_rows(jsonl_path, rows)

    # write the merged tensors
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_id, revision=cfg.model_revision)
    torch.save(_pack_tensors(prompt_ids, completion_ids, tokenizer), tensor_path)

    # remove the shards
    for i in range(num_shards):
        bank_shard_path(cfg, i, num_shards).unlink()

    # debug
    n_correct = sum(r["correct"] for r in rows)
    print(f"reduced {num_shards} shard(s) -> {len(rows)} rows, "
          f"correct {n_correct}/{len(rows)} ({n_correct / max(len(rows), 1):.2%}) -> {jsonl_path.name}")
    return jsonl_path, tensor_path

# Token tensors for teacher-forced evaluation (left-pad prompts, right-pad completions).
def _pack_tensors(prompt_ids, completion_ids, tokenizer) -> dict:
    pad_id = (tokenizer.pad_token_id if tokenizer.pad_token_id is not None
              else tokenizer.eos_token_id)
    max_prompt = max(len(p) for p in prompt_ids) # max prompt length
    max_comp = max(len(c) for c in completion_ids) # max completion length
    L = max_prompt + max_comp 
    N = len(prompt_ids)
    input_ids = torch.full((N, L), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((N, L), dtype=torch.long)
    completion_mask = torch.zeros((N, L), dtype=torch.bool)
    for i, (p_ids, c_ids) in enumerate(zip(prompt_ids, completion_ids)):
        p_start = max_prompt - len(p_ids)
        input_ids[i, p_start:max_prompt] = torch.tensor(p_ids)      # left-padded
        attention_mask[i, p_start:max_prompt] = 1                   # left-padded
        c_end = max_prompt + len(c_ids) 
        input_ids[i, max_prompt:c_end] = torch.tensor(c_ids)        # right-padded
        attention_mask[i, max_prompt:c_end] = 1
        completion_mask[i, max_prompt:c_end] = True

    return {"input_ids": input_ids,
            "attention_mask": attention_mask,
            "completion_mask": completion_mask}
