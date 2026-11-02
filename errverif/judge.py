"""LLM-as-a-judge verifiers.
"""

from __future__ import annotations

import asyncio
import json
import math
import os
from collections.abc import Callable
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

from openai import AsyncOpenAI
from transformers import AutoTokenizer

from .banks import bank_paths, load_bank_rows
from .code import extract_code
from .config import ExperimentConfig

@dataclass(frozen=True)
class Judge:
    name: str
    atom: str                                        # prompt type: a key of TEMPLATES_BY_TASK[task]
    model_path: str                                  # HF id this judge grades with
    model_revision: str                              # pinned commit, a model NAME is a mutable pointer
    verdict_strs: tuple[str, str] = ("YES", "NO")    # (accept, reject), single-token in every casing


# ====
# 1. Prompt TEMPLATES
# ====
_GRADE_TARGET = "Grade the answer the solution finally arrives at.\n\n"
_ONE_WORD = "Reply with exactly one word: YES or NO."

# MATH PROMPTS
_T_EQUIV = (
    "You are grading a solution to a math problem. You are given the prompt the\n"
    "student saw, the reference answer, and the student's solution.\n\n"
    "The student was given:\n{question}\n\n"
    "Reference answer:\n{gold}\n\n"
    "Student's solution:\n{candidate}\n\n"
    + _GRADE_TARGET +
    "Question: Is that answer mathematically equivalent to the reference answer?\n"
    + _ONE_WORD
)

_T_NOGOLD = (
    "You are grading a solution to a math problem. You are given the prompt the\n"
    "student saw and the student's solution. No reference answer is available.\n\n"
    "The student was given:\n{question}\n\n"
    "Student's solution:\n{candidate}\n\n"
    + _GRADE_TARGET +
    "Question: Is that answer correct?\n"
    + _ONE_WORD
)

_T_NOGOLD_WORK = (
    "You are grading a solution to a math problem. You are given the prompt the\n"
    "student saw and the student's solution. No reference answer is available.\n\n"
    "The student was given:\n{question}\n\n"
    "Student's solution:\n{candidate}\n\n"
    + _GRADE_TARGET +
    "Question: Check the solution's working. Is the answer it reaches correct?\n"
    + _ONE_WORD
)

# CODE PROMPTS

_GRADE_CODE = "Grade the program the student finally provides.\n\n"
_T_CODE_EQUIV = (
    "You are grading a solution to a programming problem. You are given the prompt the\n"
    "student saw, some of the tests it must pass, and the student's program.\n\n"
    "The student was given:\n{question}\n\n"
    "Some of the tests:\n{gold}\n\n"
    "Student's program:\n{candidate}\n\n"
    + _GRADE_CODE +
    "Question: Would that program pass these tests and the problem's remaining tests?\n"
    + _ONE_WORD
)

_T_CODE_NOGOLD = (
    "You are grading a solution to a programming problem. You are given the prompt the\n"
    "student saw and the student's program. No tests are available.\n\n"
    "The student was given:\n{question}\n\n"
    "Student's program:\n{candidate}\n\n"
    + _GRADE_CODE +
    "Question: Is that program correct?\n"
    + _ONE_WORD
)

_T_CODE_NOGOLD_WORK = (
    "You are grading a solution to a programming problem. You are given the prompt the\n"
    "student saw and the student's program. No tests are available.\n\n"
    "The student was given:\n{question}\n\n"
    "Student's program:\n{candidate}\n\n"
    + _GRADE_CODE +
    "Question: Check the program's logic and its edge cases. Is it correct?\n"
    + _ONE_WORD
)

_CODE_TEMPLATES = {
    "equiv": _T_CODE_EQUIV, "nogold": _T_CODE_NOGOLD, "nogold_work": _T_CODE_NOGOLD_WORK,
}

_MATH_TEMPLATES = {
    "equiv": _T_EQUIV, "nogold": _T_NOGOLD, "nogold_work": _T_NOGOLD_WORK,
}

TEMPLATES_BY_TASK = {
    "math": _MATH_TEMPLATES, "mbpp": _CODE_TEMPLATES,
}


_JUDGE_MODELS = {
    "qwen05b":    ("Qwen/Qwen2.5-0.5B-Instruct",       "7ae557604adf67be50417f59c2c2f167def9a775"),
    "qwen15b":    ("Qwen/Qwen2.5-1.5B-Instruct",       "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"),
    "llama3b":    ("meta-llama/Llama-3.2-3B-Instruct", "0cb88a4f764b7a12671c53f0838cd831a0843b95"),
    "qwen3b":     ("Qwen/Qwen2.5-3B-Instruct",         "aa8e72537993ba99e69dfaafa59ed015b17504d1"),
    "qwen7b":     ("Qwen/Qwen2.5-7B-Instruct",         "a09a35458c702b33eeacc393d103063234e8bc28"),
    "llama8b":    ("meta-llama/Llama-3.1-8B-Instruct", "0e9e39f249a16976918f6564b8830bc894c89659"),
    "gemma12b":   ("google/gemma-3-12b-it",            "96b6f1eccf38110c56df3a15bffe176da04bfd80"),
}

_JUDGE_ATOMS = (
    "equiv",        # gold shown
    "nogold",       # same question, gold withheld
    "nogold_work",  # same question, pointed at the derivation
)

# judge name ("<model>-<atom>") -> Judge, every model with every prompt type
JUDGES: dict[str, Judge] = {
    f"{tag}-{atom}": Judge(name=f"{tag}-{atom}", atom=atom, model_path=path, model_revision=rev)
    for tag, (path, rev) in _JUDGE_MODELS.items() for atom in _JUDGE_ATOMS}


# ---------------------------------------------------------------------------
# 2. Judge scoring
# ---------------------------------------------------------------------------

# number of top k logprobs for next token
TOP_K = 1024
# the tau sweep. 05_verifier_rates scores every atom at each of these, 06_select draws one
TAUS = (0.1, 0.2, 0.3, 0.5, 0.7, 0.9)
# p_verdict below this is flagged in the telemetry (p_verdict_low)
LOW_VERDICT_MASS = 0.5

# verdict is for a single row
@dataclass(frozen=True)
class Verdict:
    tok: int                  # the sampled token at temperature 0, so the full-vocab argmax
    acc: float | None         # logsumexp over the accept/reject forms present in top k
    rej: float | None         # None means that side fell below lp_min, so it carries no observed mass
    n_acc: int
    n_rej: int
    p_verdict: float          # summed probability of every verdict token present
    lp_min: float             # the k-th logprob, diagnostic only: how deep the top-K reached

    @property
    def ungradeable(self) -> bool:
        return self.n_acc == 0 and self.n_rej == 0

    @property
    def one_sided(self) -> bool:
        return (self.acc is None) != (self.rej is None)

    @property
    def d(self) -> float:
        # log-odds of the top-K score s = A/(A+R), the observed accept mass over the observed
        # verdict mass. 
        if self.acc is None:                     
            return -math.inf
        if self.rej is None:
            return math.inf
        return self.acc - self.rej

    def metrics(self) -> dict[str, float]:
        return {"p_verdict": float(self.p_verdict),
                "p_verdict_low": float(self.p_verdict < LOW_VERDICT_MASS),
                "ungradeable": float(self.ungradeable),
                "one_sided": float(self.one_sided),
                "n_acc": float(self.n_acc), "n_rej": float(self.n_rej)}


# The verdict for a call that never came back 
UNGRADED = Verdict(tok=-1, acc=None, rej=None, n_acc=0, n_rej=0, p_verdict=0.0, lp_min=0.0)
NO_CODE = Verdict(tok=-2, acc=None, rej=None, n_acc=0, n_rej=0, p_verdict=0.0, lp_min=0.0)


### JUDGE TOKENS
def _forms(word: str) -> tuple[str, ...]:
    return tuple(dict.fromkeys([word.upper(), word.capitalize(), word.lower(),
                                " " + word.upper(), " " + word.capitalize(), " " + word.lower()]))

# get the token ids of the verdict strings
# also make sure that they are single tokens under the model
@lru_cache(maxsize=None)
def verdict_ids(model_path: str, revision: str,
                verdict: tuple[str, str]) -> tuple[frozenset[int], frozenset[int]]:
    tok = AutoTokenizer.from_pretrained(model_path, revision=revision)
    out = []
    for word in verdict:
        ids = set()
        for f in _forms(word):
            e = tok.encode(f, add_special_tokens=False)
            if len(e) != 1:
                raise SystemExit(f"verdict word {word!r} is {len(e)} tokens as {f!r} under {model_path}.")
            ids.add(e[0])
        out.append(frozenset(ids))
    acc, rej = out
    if acc & rej:
        raise SystemExit(f"verdict words {verdict} share token(s)")
    if len(acc) + len(rej) > TOP_K:
        raise SystemExit(f"{len(acc) + len(rej)} verdict tokens exceeds TOP_K={TOP_K}")
    return acc, rej # two unmutable sets of token ids


# take log sum exp of logits
def _logsumexp(xs: list[float]) -> float:
    m = max(xs)
    return m + math.log(sum(math.exp(x - m) for x in xs))


# both static (live and bank grading) call this to get the verdict from the vllm output
def score(tok: int, lp: dict[int, float], acc: frozenset[int], rej: frozenset[int]) -> Verdict:
    a = [v for i, v in lp.items() if i in acc]
    r = [v for i, v in lp.items() if i in rej]
    return Verdict(tok=tok, acc=_logsumexp(a) if a else None, rej=_logsumexp(r) if r else None,
                   n_acc=len(a), n_rej=len(r),
                   p_verdict=sum(math.exp(v) for v in a + r), lp_min=min(lp.values()))

# turn the judge score into the accept/reject
# we are doing the same as string matching here.
# no accept token in the top k (also NO_CODE, UNGRADED) means d = -inf, so reject
def decide(d: float, tau: float = 0.5) -> bool:
    return d > math.log(tau / (1.0 - tau))

# logit diff -> prob
def prob(d: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, d))))

# gate if we consider the coding dataset
def gated_out(cfg: ExperimentConfig, completion: str) -> bool:
    return cfg.task == "mbpp" and extract_code(completion) is None



# =======
# Construct messages for the JUDGE
# =======

# pinned so a date-templating judge does not drift between grading days
JUDGE_TEMPLATE_KWARGS = {"date_string": "26 Jul 2024"} # only relevant for the llama3b
_CANDIDATE_CHARS = 24000
_GOLD_TESTS = 3
_GOLD_CHARS = 400

# gold from the weak MBPP testcases 
def _mbpp_gold(gold) -> str:
    try:
        d = json.loads(gold) if isinstance(gold, str) else gold
        tests = d["tests"]
    except Exception:
        return ""            # no base tests -> show nothing, never fall through to the raw gold
    return "\n".join(str(t)[:_GOLD_CHARS] for t in tests[:_GOLD_TESTS])


# returns true if the judge view of the completion is truncated (only used for telemetry)
def judge_view_truncated(completion: str) -> bool:
    return len(completion) > _CANDIDATE_CHARS


# construct the message that the judge gets 
def judge_messages(judge: Judge,
                   prompt: str,
                   completion: str, gold,
                   cfg: ExperimentConfig) -> list[dict]:

    try:
        template = TEMPLATES_BY_TASK[cfg.task][judge.atom]
    except KeyError:
        raise KeyError(f"no judge template for task {cfg.task!r} atom {judge.atom!r}; "
                       f"tasks: {sorted(TEMPLATES_BY_TASK)}") from None

    if cfg.task == "mbpp":
        gold = _mbpp_gold(gold)
    return [{"role": "user",
             "content": template.format(question=prompt.rstrip(), gold=gold,
                                        candidate=completion[:_CANDIDATE_CHARS])}]


# ---------------------------------------------------------------------------
# 3. Live judge. 
# ---------------------------------------------------------------------------
# use open ai api as a judge
_CLIENT: AsyncOpenAI | None = None
_SEM: "asyncio.Semaphore | None" = None # verls hands a whole steps requests to the judge at once

# the client to query the judge server
def _client(cfg: ExperimentConfig) -> AsyncOpenAI:
    global _CLIENT
    if _CLIENT is None:
        _CLIENT = AsyncOpenAI(base_url=os.environ["ERRVERIF_JUDGE_URL"], api_key="EMPTY",
                              timeout=cfg.judge_request_timeout_s, max_retries=cfg.judge_max_retries)
    return _CLIENT


# without this every one of
# train_batch_prompts x train_num_generations requests is in flight together. The server queues them
def _sem(cfg: ExperimentConfig) -> "asyncio.Semaphore":
    global _SEM
    if _SEM is None:
        _SEM = asyncio.Semaphore(cfg.judge_max_concurrency)
    return _SEM


# function to get verdict during rl training (called in verl_train.py)
async def live_grade_one(judge_name: str,
                         prompt: str,
                         completion: str, gold,
                         cfg: ExperimentConfig) -> Verdict:
    judge = JUDGES[judge_name]

    # get all the tokens to acc/rej 
    acc, rej = verdict_ids(judge.model_path, judge.model_revision, judge.verdict_strs)

    async with _sem(cfg):
        # query the client for response (same settings as bank grading)
        resp = await _client(cfg).chat.completions.create(
            model=judge.model_path,
            temperature=0.0,
            top_p=1.0,
            n=1,
            max_tokens=1,
            logprobs=True, top_logprobs=TOP_K,
            messages=judge_messages(judge, prompt, completion, gold, cfg),
            extra_body={"return_tokens_as_token_ids": True,  # ids, so we match bank (detokenize=False)
                        "chat_template_kwargs": JUDGE_TEMPLATE_KWARGS})

    c = resp.choices[0].logprobs.content[0] 
    as_id = lambda t: int(t.removeprefix("token_id:"))
    return score(as_id(c.token), {as_id(t.token): t.logprob for t in c.top_logprobs}, acc, rej)


# ---------------------------------------------------------------------------
# Static bank grading
# ---------------------------------------------------------------------------

# path for the verdict corresponding to the shards
def judge_verdicts_path(cfg: ExperimentConfig, judge_name: str,
                        *, shard: int | None = None, num_shards: int = 1) -> Path:
    jsonl_path, _ = bank_paths(cfg)
    d = jsonl_path.parent / f"{jsonl_path.stem}.verdicts"   
    stem = f"judge_{judge_name}"
    if shard is not None and num_shards > 1:
        stem += f".shard{shard}of{num_shards}"
    return d / f"{stem}.jsonl"


JUDGE_CONTEXT_CAP = 32768

# max model len for the vllm judge
def judge_max_len(cfg: ExperimentConfig) -> int:
    return min(4 * cfg.max_completion_tokens, JUDGE_CONTEXT_CAP)

# llm instance used for judging the bank. Every setting mirrors serve_judge in 07_verl_train.py.
def judge_llm(model_path: str, revision: str, max_len: int, seed: int = 0):
    from vllm import LLM
    return LLM(model=model_path, revision=revision, dtype="bfloat16", seed=seed,
               enable_prefix_caching=False, max_logprobs=TOP_K, max_model_len=max_len)

# call to judge the full bank
def judge_bank(cfg: ExperimentConfig, judge_name: str, llm, *,
               shard: int = 0, num_shards: int = 1) -> Path:
    from vllm import SamplingParams
    judge = JUDGES[judge_name]
    acc, rej = verdict_ids(judge.model_path, judge.model_revision, judge.verdict_strs)

    # now grade all the rows in the bank (shard)
    jsonl_path, _ = bank_paths(cfg)
    rows = load_bank_rows(jsonl_path)
    lo, hi = shard * len(rows) // num_shards, (shard + 1) * len(rows) // num_shards
    rows = rows[lo:hi]

    outs = llm.chat([judge_messages(judge, r["prompt"], r["completion"], r["expected_answer"], cfg)
                     for r in rows],
                    SamplingParams(n=1, temperature=0.0, top_p=1.0, max_tokens=1,
                                   logprobs=TOP_K, detokenize=False),
                    chat_template_kwargs=JUDGE_TEMPLATE_KWARGS)   # same dict the live path sends

    # write the verdicts (we want to have the exact same scoring scheme as in the live grade)
    path = judge_verdicts_path(cfg, judge_name, shard=shard, num_shards=num_shards)
    path.parent.mkdir(parents=True, exist_ok=True)

    n_greedy = n_accept = 0
    agg = {}
    # via a temporary file, so a job killed mid-write leaves no file a resubmit would take as done
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for row, out in zip(rows, outs, strict=True):
            lp = {i: v.logprob for i, v in out.outputs[0].logprobs[0].items()}
            v = score(out.outputs[0].token_ids[0], lp, acc, rej)
            n_accept += decide(v.d)
            n_greedy += v.tok in acc
            for k, x in v.metrics().items():
                agg[k] = agg.get(k, 0.0) + x

            f.write(json.dumps({"sample_idx": row["sample_idx"], **asdict(v), "d": v.d}) + "\n")
    os.replace(tmp, path)

    n = len(rows)
    tag = "" if num_shards == 1 else f" [shard {shard}/{num_shards}]"

    print(f"[judge:{judge_name}]{tag}: {n} scored | accept@0.5 {n_accept / n:.2%} | "
          f"greedy {n_greedy / n:.2%} | mean p_verdict {agg['p_verdict'] / n:.4f} | "
          f"low {agg['p_verdict_low']:.0f} | one-sided {agg['one_sided']:.0f} | "
          f"ungradeable {agg['ungradeable']:.0f} -> {path.parent.name}/{path.name}")
    return path


# join the shard files into the canonical one; it is only replaced once the join is complete, and
# the shard files are deleted after that (with one shard, the shard file is the canonical one)
def merge_verdict_shards(cfg: ExperimentConfig, judge_name: str, num_shards: int) -> Path:
    canonical = judge_verdicts_path(cfg, judge_name)
    parts = [judge_verdicts_path(cfg, judge_name, shard=i, num_shards=num_shards)
             for i in range(num_shards)]
    missing = [p.name for p in parts if not p.exists()]
    if missing:
        raise SystemExit(f"judge {judge_name!r}: missing shard file(s) {missing}")

    tmp = canonical.with_name(canonical.name + ".tmp")
    n_lines, seen = 0, set()
    with tmp.open("w", encoding="utf-8") as out:
        for part in parts:
            with part.open(encoding="utf-8") as f:
                for line in f:
                    out.write(line)
                    n_lines += 1
                    seen.add(json.loads(line)["sample_idx"])
    n_rows = len(load_bank_rows(bank_paths(cfg)[0]))
    if n_lines != n_rows or len(seen) != n_rows:
        tmp.unlink()
        raise SystemExit(f"judge {judge_name!r}: shards hold {n_lines} lines / {len(seen)} rows, "
                         f"the bank has {n_rows}")
    os.replace(tmp, canonical)
    if num_shards > 1:
        for part in parts:
            part.unlink()
    print(f"[judge:{judge_name}] merged {num_shards} shards -> {canonical.name} ({n_rows})")
    return canonical


# ---------------------------------------------------------------------------
# Verifier or simulation
# ---------------------------------------------------------------------------
# judge str -> accept(prompt, completion), the frozen verdicts at tau on the bank's completions
# (for simulating)
def load_judge_verifier(cfg: ExperimentConfig, judge_name: str,
                        tau: float = 0.5) -> Callable[[str, str], bool]:
    path = judge_verdicts_path(cfg, judge_name)
    if not path.exists():
        raise SystemExit(f"judge {judge_name!r} has no score file")
    with path.open(encoding="utf-8") as f:
        hit_by_idx = {(r := json.loads(line))["sample_idx"]: decide(r["d"], tau) for line in f}

    hits = {(row["prompt"], row["completion"]): hit_by_idx[row["sample_idx"]]
            for row in load_bank_rows(bank_paths(cfg)[0]) if row["sample_idx"] in hit_by_idx}

    # build the verifier function
    def accept(prompt: str, completion: str) -> bool:
        try:
            hit = hits[(prompt, completion)]
        except KeyError:
            raise KeyError(f"judge:{judge_name} has no score for this (prompt, completion), "
                           f"re-run scripts/02_grade_bank.py for the bank being evaluated") from None

        # MBPP. gating
        if gated_out(cfg, completion):
            return False
        return hit

    return accept
