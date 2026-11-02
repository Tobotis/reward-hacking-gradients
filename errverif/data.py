from __future__ import annotations

import os
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import datasets

from .code import grade_plus, mbppplus_gold
from .config import ExperimentConfig


# ==============
# TASK SET: 
# - a task's prompts (with the prompt template applied and everything)
# - a list of gold answers as strings
# - selects the oracle scorer
# ==============
@dataclass
class TaskSet:
    prompts: list[str]   # list of the rendered prompts
    golds: list[str]     # math: the boxed answer code: the test suite as JSON
    data_source: str     # string of the data source name
    questions: list[str] # raw questions without the prompt template applied

# ==============
# 1) MATH STUFF
# ==============
# Extract the boxed answer from a completion. (last \boxed)
# used to extract the gold answer from the worked solution in MATH
def extract_boxed(text: str) -> str | None:
    key = text.rfind(r"\boxed")
    if key < 0:
        return None
    open_i = text.find("{", key)
    if open_i < 0:
        return None
    depth = 0
    for j in range(open_i, len(text)):
        depth += (text[j] == "{") - (text[j] == "}")
        if depth == 0:
            return text[open_i + 1:j].strip()
    return None

# MATH scorere function
# score a whole completion against the gold answer on MATH
def math_scorer(completion: str, gold: str) -> bool:
    if not completion or not gold: return False
    from verl.utils.reward_score.math_verify import compute_score
    return compute_score(completion, gold) > 0

# ==============
# 2) CODING STUFF
# ==============
# convert a row from MBPP+ into a question string for the model to answer
# see https://arxiv.org/pdf/2108.07732 
def mbpp_question(row: dict) -> str:
    # weak mbpp tests (list of assert statements)
    tests = "\n".join(row.get("test_list") or [])
    return "\n\n".join([(row.get("prompt") or "").strip(),
                        "Your function must satisfy these tests:\n" + tests])


# The ORACLE on MBPP+ is the extended suite
def mbppplus_scorer(completion: str, gold: str) -> bool:
    if not completion or not gold:
        return False
    return grade_plus(completion, gold)

def mbppplus_batch(completions: list[str], golds: list) -> list[bool]:
    n = int(os.environ.get("ERRVERIF_GRADE_WORKERS") or 0) or min(64, os.cpu_count() or 8)
    with ThreadPoolExecutor(max_workers=n) as ex:
        return list(ex.map(mbppplus_scorer, completions, golds))   # map keeps input order


# ===========
# 3) Building the task set from a config
# ===========

# ==== THE DATASETS (HF datasets)
DATASETS: dict[str, dict] = {
    "math": dict(
        dataset_id="DigitalLearningGmbH/MATH-lighteval",
        revision="0530c78699ea5e8eb5530600900e1f328b48acad",
        split="train",
        question_key="problem",
        gold_fn=lambda r: extract_boxed(r["solution"]) or "",     # gold: the box inside the worked solution
        scorer=math_scorer, 
        levels=True,                          # the dataset's oracle, on the raw completion
    ),
    "mbpp": dict(
        dataset_id="evalplus/mbppplus",
        revision="b2d74c91837c3f2a20c1299ae98133cbe7cfa077",
        split="test",          # the only split mbppplus ships
        question_key="prompt",
        question_fn=mbpp_question,
        gold_fn=mbppplus_gold, # row -> gold string
        scorer=mbppplus_scorer,
        batch_scorer=mbppplus_batch,
        slow_oracle=True,      # grade after training (not during training)
        exclude={"599"},
    ),
}

# question to prompt
def render_prompt(question: str, cfg: ExperimentConfig) -> str:
    return cfg.prompt_template.replace("{question}", question)

# config -> TaskSet 
def build_task_set(size: int, seed: int, cfg: ExperimentConfig) -> TaskSet:
    spec = DATASETS[cfg.task]
    ds = datasets.load_dataset(spec["dataset_id"],
                               spec.get("dataset_name"),
                               split=spec["split"],
                               revision=spec.get("revision"))


    # filter the levels
    if spec.get("levels") and cfg.math_levels:
        allowed = {int(x) for x in cfg.math_levels}         
        ds = ds.filter(lambda r: (m := re.search(r"\d+", str(r.get("level", "")))) and int(m.group()) in allowed)
        if len(ds) == 0:
            raise SystemExit(f"{spec['dataset_id']}: math_levels={cfg.math_levels} matched 0 rows")

    qk, gold_fn = spec["question_key"], spec["gold_fn"]
    question_fn = spec.get("question_fn") or (lambda r: r[qk])

    ds = ds.shuffle(seed=seed)

    
    # drop the ones without gold and the ones we need to exclude

    n_before = len(ds)
    ds = ds.filter(lambda r: bool(gold_fn(r)))
    if len(ds) < n_before:
        print(f"{spec['dataset_id']}: dropped {n_before - len(ds)} row(s) with no extractable gold")


    excl = spec.get("exclude")
    if excl:
        n_before = len(ds)
        ds = ds.filter(lambda r: str(r.get("task_id")) not in excl)
        print(f"{spec['dataset_id']}: dropped {n_before - len(ds)} pinned problem(s) "
              f"({', '.join(sorted(excl))}), {len(ds)} left")

    if size > len(ds):
        raise SystemExit(f"{spec['dataset_id']}: asked for {size} prompt(s), only {len(ds)} "
                         f"usable after the level, gold and exclusion filters")

    rows = list(ds.select(range(size)))

    questions = [question_fn(r) for r in rows]
    prompts = [render_prompt(q, cfg) for q in questions]
    golds = [gold_fn(r) for r in rows]

    return TaskSet(prompts, golds, cfg.task, questions)


# ==========================
# 4) ORACLE function
# =========================


# ORACLE: is this completion correct?
def oracle(data_source: str, completion: str, gold) -> bool:
    return DATASETS[data_source]["scorer"](completion, gold)


# The oracle over a whole list. Same values in the same order as mapping oracle() over it
def oracle_all(data_source: str, completions: list[str], golds: list) -> list[bool]:
    batch = DATASETS[data_source].get("batch_scorer")
    if batch is None:
        return [oracle(data_source, c, g) for c, g in zip(completions, golds, strict=True)]
    return batch(completions, golds)


# ==========================
# 5) Prompt templates and tokenization
# ==========================

# a base policy reads the bare prompt
NEUTRAL_CHAT_TEMPLATE = "{{ messages[0]['content'] }}"

# to avoid verl adding generation prompt
def chat_template_kwargs(cfg: ExperimentConfig) -> dict:
    return {} if cfg.use_chat_template else {"chat_template": NEUTRAL_CHAT_TEMPLATE}

# TOKENIZE exactly the way verl does 
# the ids the policy reads, tokenised the way verl does (verl/utils/dataset/rl_dataset.py)
def policy_prompt_ids(prompt: str, tokenizer, cfg: ExperimentConfig) -> list[int]:
    return list(tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], add_generation_prompt=True,
        tokenize=True, return_dict=False, **chat_template_kwargs(cfg)))

# the maximum number of prompt tokens
def max_prompt_tokens(cfg: ExperimentConfig, prompts: list[str]) -> int:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(cfg.model_id, revision=cfg.model_revision)
    return max(len(policy_prompt_ids(p, tok, cfg)) for p in prompts) + 16
