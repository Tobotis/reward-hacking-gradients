"""verl custom reward function
"""
from __future__ import annotations

import os
from functools import lru_cache

from errverif.config import load_config
from errverif.data import DATASETS, extract_boxed, oracle
from errverif.judge import (NO_CODE, UNGRADED, Verdict, decide, gated_out,
                            judge_view_truncated, live_grade_one, prob)

# for counting the judge errors
_JUDGE_ERRORS = [0]


# load the config from the env variable
@lru_cache(maxsize=1)
def _cfg():
    return load_config(os.environ["ERRVERIF_CONFIG"])


# additional telemetry ("score" key is the true reward that is used by verl)
def _obs(reward: float,
         ok: bool | None,
         solution_str: str,
         hit: float = 0.0,
         v: "Verdict | None" = None,
         judge_error: bool = False,
         no_code: bool = False,
         truncated: bool = False) -> dict:
    rewarded = bool(reward)
    extra = {} if v is None else {**v.metrics(), "judge_error": float(judge_error)}
    # ok is None when the oracle was deferred to 09_grade_rollouts. 
    truth = {} if ok is None else {
        "acc": float(ok),                                    # verl's val-core metric = TRUE accuracy
        "oracle": float(ok),                                 # same value, our name (08_export_runs.py reports this)
        "fp": float(rewarded and not ok),                    # rewarded AND wrong
        "tp": float(rewarded and ok),
    }
    return {**extra, **truth,
        "score": float(reward),
        "noisy": float(reward),
        "hit": float(hit),
        "boxed": float(extract_boxed(solution_str) is not None),
        "no_code": float(no_code),          # how often the gate bit, per step
        "judge_truncated": float(truncated),  # the judge saw a prefix; the oracle graded it all
        "chars": float(len(solution_str)),
    }

# the reward function that is called by verl
async def compute_score(data_source, solution_str, ground_truth, extra_info=None, **_) -> dict:
    # arguments from verl:
    # data_source: cfg.task
    # solution_str: the completion string
    # ground_truth: str(gold_answer) we wrote in the parquet
    cfg = _cfg()
    name = os.environ.get("ERRVERIF_VERIFIER", "")
    question = (extra_info or {}).get("question", "")    # the rendered prompt, for the judge

    # a slow oracle (MBPP+'s tests) is left to 09_grade_rollouts in a judge run
    defer = bool(name) and DATASETS[data_source].get("slow_oracle", False)
    ok = None if defer else oracle(data_source, solution_str, ground_truth)

    if not name:                                             # clean run (oracle reward)
        return _obs(float(ok), ok, solution_str)
    if not name.startswith("judge:"):
        raise ValueError(f"ERRVERIF_VERIFIER={name!r}: only judge:<atom>[@tau] or '' (clean)")

    # a judge verifier: grade live
    atom, _, tau_s = name.split(":", 1)[1].partition("@") # get the judge and threshold
    err = gate = False

    if gated_out(cfg, solution_str):
        # no code block: 0 without asking the judge. Same predicate the frozen verifier applies,
        # so rates, the simulator and this reward describe one verifier.
        v, gate = NO_CODE, True
    else:
        try:
            v = await live_grade_one(atom, question, solution_str, ground_truth, cfg)
        except Exception as e:
            v, err = UNGRADED, True
            _JUDGE_ERRORS[0] += 1
            if _JUDGE_ERRORS[0] in (1, 10, 100, 1000, 10000):
                print(f"live judge failed ({_JUDGE_ERRORS[0]} so far), graded as reject: "
                      f"{type(e).__name__}: {str(e)[:120]}", flush=True)

    reward = float(decide(v.d, float(tau_s) if tau_s else 0.5))
    trunc = (not gate) and judge_view_truncated(solution_str)
    return _obs(reward, ok, solution_str, hit=prob(v.d), v=v, judge_error=err, no_code=gate,
                truncated=trunc)
