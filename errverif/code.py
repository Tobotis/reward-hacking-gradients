"""
Running a completion's code against a problem's unit tests.

1. Extracting code (completion --> code)

2. Running the code against the tests (code + tests --> pass/fail)
- No code block scores 0 without executing, which is what verl's own scorer does.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile

# extraction code from completion
def extract_code(completion: str) -> str | None:
    """verl's sandbox_fusion scorer (reward_score/sandbox_fusion/__init__.py), as a function."""
    if "```python" in completion:
        return completion.split("```python")[-1].split("```")[0] # last python 
    if "```" not in completion:
        return None 

    solution = completion.split("```")[1]
    if "\n" in solution:
        first_line, rest = solution.split("\n", 1)
        if first_line.strip().isalpha():          # a language tag, not code
            solution = rest

    return solution


# ---------------------------------------------------------------------------------------------
# MBPP+ (EvalPlus)
# ---------------------------------------------------------------------------------------------

# the extended suite is one script that raises once or not at all, so the oracle is binary.
_PLUS_RUNNER = r'''
import json, sys
payload = json.loads(sys.stdin.read())
ns = {}
try:
    exec(payload["setup"] + "\n" + payload["code"], ns)
except BaseException:
    print("FAIL"); raise SystemExit(0)
try:
    exec(payload["plus"], ns)
except BaseException:
    print("FAIL"); raise SystemExit(0)
print("PASS")
'''

# 7k chars over hundreds of inputs, so more than the base asserts need
PLUS_TIMEOUT = 30

# construct the gold string for a row
def mbppplus_gold(row: dict) -> str:
    """Get the gold string for a row in the MBPP+ dataset."""
    plus = row.get("test") or ""
    base = list(row.get("test_list") or [])
    if not plus or not base:
        return ""
    setup = "\n".join(row.get("test_imports") or [])
    return json.dumps({"plus": plus, "tests": base, "setup": setup}, ensure_ascii=False)

# take the completion and grade it against the tests
def grade_plus(completion: str, gold: str) -> bool:
    code = extract_code(completion)
    return run_plus(code, gold) if code is not None else False

# run extracted code against tests
def run_plus(code: str, gold: str) -> bool:
    gold = json.loads(gold)
    payload = json.dumps({"code": code, "setup": gold.get("setup", ""), "plus": gold.get("plus")})
    # create temporary dir to run the tests in
    with tempfile.TemporaryDirectory(prefix="errverif-plus-") as box:
        try:
            out = subprocess.run([sys.executable, "-c", _PLUS_RUNNER], input=payload,
                                 capture_output=True, text=True, errors="replace",   # tests may print
                                 timeout=PLUS_TIMEOUT, cwd=box)                    # invalid UTF-8
        except subprocess.TimeoutExpired:
            return False
    return out.stdout.strip().endswith("PASS")


