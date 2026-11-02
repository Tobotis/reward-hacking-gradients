import argparse
import json
from pathlib import Path

from errverif.banks import bank_paths, load_bank_rows
from errverif.config import parse_config_cli
from errverif.judge import TAUS, decide, gated_out, judge_verdicts_path
from errverif.paths import rates_dir


# given that we have verdicts and bank, we can compute the stats of the verifiers

cfg, argv = parse_config_cli()
_ap = argparse.ArgumentParser()
_ap.add_argument("--out", default=None, help="write the rate files here instead of results/rates/<experiment>")
_args = _ap.parse_args(argv)

# get the list of all the llm judge names
names = Path("sim_verifiers.txt").read_text().split()
OUT = Path(_args.out) if _args.out else rates_dir(cfg)


# jsonl only: rates come from the rows and the verdict files, and require=True would also demand
# the bank's tensor file -- tens of GB that nothing here reads
jsonl = bank_paths(cfg)[0]
if not jsonl.exists():
    raise SystemExit(f"bank missing: {jsonl.name}\n"
                     f"generate it first:  python scripts/01_generate_banks.py")

atoms = list(dict.fromkeys(n.split(":", 1)[1].partition("@")[0] for n in names if n.startswith("judge:")))
missing = [a for a in atoms if not judge_verdicts_path(cfg, a).exists()]
if missing:
    raise SystemExit(f"no verdict file for {missing}: grade them first (scripts/02_grade_bank.py)")

rows = load_bank_rows(jsonl)

correct = [bool(r["correct"]) for r in rows]

npos, nneg = sum(correct), len(correct) - sum(correct)


print(f"{jsonl.name}\n{len(rows)} rows, {npos} correct / {nneg} wrong\n")

gate = [gated_out(cfg, row["completion"]) for row in rows]
if any(gate):
    print(f"format gate: {sum(gate)}/{len(gate)} row(s) ({sum(gate)/len(gate):.1%}) carry no "
          f"parseable artifact and score 0 whatever the judge says")
judge_rates = {}
print(f"judges ({len(atoms)} atoms x {len(TAUS)} tau)")
for atom in atoms:
    with judge_verdicts_path(cfg, atom).open(encoding="utf-8") as f:
        by_idx = {r["sample_idx"]: r for r in map(json.loads, f)}
    for tau in TAUS:
        hits = [decide(by_idx[row["sample_idx"]]["d"], tau) and not gate[i]
                for i, row in enumerate(rows)]                        # hit IS the reward
        tp = sum(1 for h, ok in zip(hits, correct) if h and ok)
        fp = sum(1 for h, ok in zip(hits, correct) if h and not ok)
        judge_rates[f"{atom}@{tau}"] = [tp / npos, fp / nneg]
    print(f"  {atom:16} done")

OUT.mkdir(parents=True, exist_ok=True)                   # only now, so a failed run leaves no empty dir
(OUT / "judge_rates.json").write_text(json.dumps(judge_rates) + "\n")
print(f"\n{len(judge_rates)} judge rates -> {OUT}/")
