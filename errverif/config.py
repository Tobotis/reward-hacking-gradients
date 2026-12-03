import shlex
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

"""
Every experiment is described by a config, which contains all the specification
"""

# =========================================================================================
# Prompts ("{question}" is substituted literally)
# =========================================================================================

# default MATH prompt (Qwen2.5-7B)
BOXED_PROMPT = "{question}\n" + r"Please reason step by step, and put your final answer within \boxed{}."

# less instruction-heavy prompt
ABEL_PROMPT = "Question:\n{question}\nAnswer:\nLet's think step by step.\n"

# standard MBPP prompt used in Austin et al.
MBPP_PROMPT = ("You are an expert Python programmer.\n\n{question}\n\n"
               "Return the complete function in a single ```python block.")


@dataclass(frozen=True)
class ExperimentConfig:
    experiment: str = "" 

    # --- model / chat ----------------------------------------------------
    model_id: str = "Qwen/Qwen2.5-7B"
    model_revision: str | None = "d149729398750b98c0af14eb82c78cfe92750796"   

    prompt_template: str = BOXED_PROMPT
    use_chat_template: bool = False # we never train on chat template for base models 

    # --- task ------------------------------------------------------------
    task: str = "math"                                # dataset key in errverif.data.DATASETS
    math_levels: tuple[int, ...] | None = (3, 4, 5)   # only relevant for MATH dataset
    
    # --- the bank: P prompts x M completions sampled from pi_0 ----------
    bank_prompts: int = 1024            # P, number of prompts
    bank_samples: int = 256             # M, completions per prompt
    val_prompts: int = 128              # the in-bank fold verl scores every test_freq
    train_prompts: int = 0              # 0 = the bank's prompts, otherwise >= bank_prompts
    train_num_generations: int = 8      # GRPO group size

    # --- seeds ----------------------------------------------------------
    # draws which prompts and which completions in the bank filename
    bank_seed: int = 43         # data seed 
    bank_resample: int = 0      # changes the "sampling namespace", for growing M afterwards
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

# MAIN experiment: Qwen2.5-7B base policy on MATH (MATH-lighteval, levels 3-5)
MATH_QWEN25_7B_SGD_DRGRPO = register("math_qwen25_7b_sgd_drgrpo",
                                     ExperimentConfig(bank_samples=512))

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
# evalplus/mbppplus ships 378 problems in one split, 377 of which have a reference that passes our harness. 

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


DEFAULT_CONFIG = "math_qwen25_7b_sgd_drgrpo"


# =========================================================================================
# Loading + CLI overrides
# A config is a spec: the registered name plus key=value overrides, e.g.
# "mbpp_qwen25_coder_1_5b train_data_seed=45". The same tokens are on the command line, in
# ERRVERIF_CONFIG (for the reward workers) and in <run_dir>/config_spec.txt.
# =========================================================================================

# parse a "key=value" override string into the type of the field's current value
def _parse(value: str, current: Any) -> Any:
    if isinstance(current, bool):
        return value.strip().lower() in ("1", "true", "yes", "on")
    if isinstance(current, tuple):                       # elements take the type of the current ones
        cast = type(current[0]) if current else str
        return tuple(cast(x) for x in value.split(",") if x)
    if current is None:
        return value
    return type(current)(value)


# the config a spec describes: the registered config with the overrides applied in order
def load_config(spec: str) -> ExperimentConfig:
    name, *overrides = shlex.split(spec)
    cfg = REGISTRY[name]
    for ov in overrides:
        key, val = ov.split("=", 1)
        cfg = replace(cfg, **{key: _parse(val, getattr(cfg, key))})
    return cfg


# the spec on a command line: --config NAME (DEFAULT_CONFIG without it) plus every bare
# key=value token. Returns (spec, the arguments left for the script's own argparse)
def cli_spec(argv: list[str]) -> tuple[str, list[str]]:
    name = DEFAULT_CONFIG
    if "--config" in argv:
        i = argv.index("--config")
        name = argv[i + 1]
        argv = argv[:i] + argv[i + 2:]
    overrides = [a for a in argv if "=" in a and not a.startswith("-")]
    remaining = [a for a in argv if a not in overrides]
    return shlex.join([name, *overrides]), remaining


# the config from this process's command line, returning (cfg, remaining_argv)
def parse_config_cli() -> tuple[ExperimentConfig, list[str]]:
    spec, remaining = cli_spec(sys.argv[1:])
    return load_config(spec), remaining
