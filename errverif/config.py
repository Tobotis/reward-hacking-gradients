#check2
from __future__ import annotations
import json
import os
import sys
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import Any



"""
Every experiment is described by a config, which contains all the specification
"""


@dataclass(frozen=True)
class ExperimentConfig:
    experiment: str = "" 

    # --- model / chat ----------------------------------------------------
    model_id: str = "Qwen/Qwen2.5-7B"
    model_revision: str | None = "d149729398750b98c0af14eb82c78cfe92750796"   

    # "{question}" is substituted by literal
    prompt_template: str = "{question}\n" + r"Please reason step by step, and put your final answer within \boxed{}."
    use_chat_template: bool = False # we never train on chat template for base models 

    # --- task ------------------------------------------------------------
    task: str = "math"                                # dataset key in errverif.data.DATASETS
    math_levels: tuple[int, ...] | None = (3, 4, 5)
    

    # --- the bank: P prompts x M completions sampled from pi_0 ----------
    bank_prompts: int = 1024            # P
    bank_samples: int = 256             # M, completions per prompt
    val_prompts: int = 128              # the in-bank fold verl scores every test_freq
    train_prompts: int | None = None    # None = the bank's prompts; else >= bank_prompts
    train_num_generations: int = 8      # GRPO group size

    # --- seeds ----------------------------------------------------------
    # draws which prompts and which completions in the bank filename
    bank_seed: int = 43
    bank_resample: int = 0      # > 0 redraws completions on the SAME prompts, for growing M afterwards
    train_data_seed: int = 44   # batch order (verl data.seed), vLLM generation has no seed
    vllm_seed: int = 0          # offline vllm seed

    # --- sampling --------------------------------------------------------
    max_completion_tokens: int = 4096     
    sampling_temperature: float = 1.0
    sampling_top_p: float = 1.0

    # --- train/val data --------------------------------------------------
    # prompts per optimizer step (x train_num_generations = completions).
    # The product must divide by the training-GPU count
    # 24 x 8=192 is divisible by 2, 3 and 4, so the same batch runs on a
    # 3-GPU judge runs works (one GPU serves the judge)
    train_batch_prompts: int = 24
    val_samples_per_prompt: int = 8       

    # --- judge (served LLM verifier) -------------------------------------
    judge_max_concurrency: int = 16
    reward_num_workers: int = 8     
    judge_request_timeout_s: float = 600.0
    judge_max_retries: int = 4 # bounded retry


    # --- training --------------------------------------------------------
    train_max_steps: int = 300
    train_learning_rate: float = 0.1        # constant LR (Dr. GRPO with plain SGD, see 07_verl_train.py)
    train_max_grad_norm: float = 1.0        # verl's own default. 0.0 means no clipping at all

    # --- vLLM / memory ---------------------------------------------------
    vllm_gpu_memory_utilization: float = 0.5   # colocated split: half each GPU for rollout, half for FSDP
    # (max_model_len / data.max_prompt_length are computed from the actual prompts in scripts/07_verl_train.py)

    # --- paths -----------------------------------------------------------
    banks_dir: Path = Path("banks")
    artifacts_dir: Path = Path("artifacts")
    adapters_dir: Path = Path("adapters")


# =========================================================================================
# Named runs
# =========================================================================================
REGISTRY: dict[str, ExperimentConfig] = {}

def register(name: str, cfg: ExperimentConfig) -> ExperimentConfig:
    cfg = replace(cfg, experiment=name)      
    REGISTRY[name] = cfg
    return cfg

def list_experiments() -> list[str]:
    return sorted(REGISTRY)

# MAIN experiment: Qwen2.5-7B base policy on MATH (MATH-lighteval, levels 3-5)
MATH_QWEN25_7B_SGD_DRGRPO = register("math_qwen25_7b_sgd_drgrpo",
                                     ExperimentConfig(bank_samples=512))
DEFAULT_CONFIG = "math_qwen25_7b_sgd_drgrpo"

# less instruction-heavy prompt
ABEL_PROMPT = "Question:\n{question}\nAnswer:\nLet's think step by step.\n"

MATH_LLAMA31_8B_BASE = register("math_llama31_8b_base", ExperimentConfig(
    model_id="meta-llama/Llama-3.1-8B",
    model_revision="d04e592bb4f6aa9cfee91e2e20afa771667e1d4b",
    use_chat_template=False,          # base: no template exists to apply (otherwise verl crashes)
    prompt_template=ABEL_PROMPT,      
    math_levels=(1, 2),               # simpleRL-zoo like (they use gsm8k and lv 1 only though)
    train_batch_prompts=48,           #
))

MATH_LLAMA31_8B_BASE_BS120 = register("math_llama31_8b_base_bs120", ExperimentConfig(
    model_id="meta-llama/Llama-3.1-8B",
    model_revision="d04e592bb4f6aa9cfee91e2e20afa771667e1d4b",
    use_chat_template=False,          # base: no template exists to apply (otherwise verl crashes)
    prompt_template=ABEL_PROMPT,      
    math_levels=(1, 2),               # simpleRL-zoo like (they use gsm8k and lv 1 only though)
    train_batch_prompts=120,           # avoid instabilities
    train_max_steps=200,
))

# the cheap arm; abel prompt, which is what simpleRL-reason gives this size class
MATH_QWEN25_1_5B = register("math_qwen25_1_5b", ExperimentConfig(
    model_id="Qwen/Qwen2.5-1.5B",
    model_revision="8faed761d45a263340a0528343f099c05c9a4323",
    prompt_template=ABEL_PROMPT,      
    math_levels=(3, 4, 5),            # simpleRL-zoo Hard, same tier as the 7B
    train_batch_prompts=48,
))


# ---- MBPP+ --------------------------------------------------------------------------------
# evalplus/mbppplus ships 378 problems in one split, 377 of which have a reference that passes our
# harness. 

# standard prompt used in Austin et al.:
MBPP_PROMPT = ("You are an expert Python programmer.\n\n{question}\n\n"
               "Return the complete function in a single ```python block.")


# bank_prompts = every usable problem, nothing is held out
MBPP = dict(task="mbpp", prompt_template=MBPP_PROMPT, bank_prompts=377,
            train_max_steps=150, max_completion_tokens=1024, use_chat_template=False)

MBPP_QWEN25_CODER_1_5B = register("mbpp_qwen25_coder_1_5b", ExperimentConfig(
    model_id="Qwen/Qwen2.5-Coder-1.5B",
    model_revision=None,
    **MBPP,
))


MBPP_QWEN25_CODER_7B = register("mbpp_qwen25_coder_7b", ExperimentConfig(
    model_id="Qwen/Qwen2.5-Coder-7B",
    model_revision=None,
    **MBPP,
    bank_samples=512,
))























# ====================



# ---- CLI override ----
def _override(value: str, current: Any) -> Any:
    if isinstance(current, bool):
        return value.strip().lower() in ("1", "true", "yes", "on")
    if isinstance(current, Path):
        return Path(value)
    if isinstance(current, tuple):
        return tuple(x for x in value.split(",") if x)
    if current is None:
        return value
    return type(current)(value)


# load the config by name and add overrides if necessary
def load_config(name: str | None = None, overrides: list[str] | tuple[str, ...] = ()) -> ExperimentConfig:
    name = name or os.environ.get("ERRVERIF_CONFIG", DEFAULT_CONFIG)
    if name not in REGISTRY:
        raise KeyError(f"unknown config {name!r}; choose from {list_experiments()}")

    cfg = REGISTRY[name]
    valid = {f.name for f in fields(cfg)}

    # do overrides
    for ov in overrides:
        if "=" not in ov:
            raise ValueError(f"bad override {ov!r}; expected key=value")
        key, val = ov.split("=", 1)
        if key not in valid:
            raise KeyError(f"unknown field {key!r} in override {ov!r}")
        cfg = replace(cfg, **{key: _override(val, getattr(cfg, key))})
    return cfg



# override the config from the CLI, returning (cfg, remaining_argv)
def parse_config_cli() -> tuple[ExperimentConfig, list[str]]:
    argv = sys.argv[1:]                 # get all the arguments
    name: str | None = None
    overrides: list[str] = []
    remaining: list[str] = []
    i = 0
    while i < len(argv):
        a = argv[i]
        if a in ("--config", "-c") and i + 1 < len(argv):
            name = argv[i + 1]
            i += 2
        elif "=" in a and not a.startswith("-"):
            overrides.append(a)
            i += 1
        else:
            remaining.append(a)
            i += 1
    return load_config(name, overrides), remaining


# =========================================================================================
# slug + manifest.
# =========================================================================================

# convert config to dict
def config_dict(cfg: ExperimentConfig) -> dict[str, Any]:
    d = asdict(cfg)
    for k, v in d.items():
        if isinstance(v, Path):
            d[k] = str(v)
        elif isinstance(v, tuple):
            d[k] = list(v)
    return d

# save a config in a json file
def save_resolved_config(cfg: ExperimentConfig, path: str | Path) -> None:
    Path(path).write_text(json.dumps(config_dict(cfg), indent=2, default=str) + "\n")


