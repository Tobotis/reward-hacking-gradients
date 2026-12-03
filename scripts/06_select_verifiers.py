import argparse
import json
import random
import zlib
from pathlib import Path

from errverif.banks import bank_paths, load_bank_correct
from errverif.config import DEFAULT_CONFIG, load_config
from errverif.judge import TAUS

ap = argparse.ArgumentParser()
ap.add_argument("--config", default=DEFAULT_CONFIG)

args = ap.parse_args()
cfg = load_config(args.config)
seed = zlib.crc32(cfg.experiment.encode()) % 10000
jsonl = bank_paths(cfg)[0]
theta0 = None

if jsonl.exists():
    correct = load_bank_correct(jsonl)
    theta0 = sum(correct) / len(correct)

OUT = Path("results") / f"selected_verifiers_{cfg.experiment}.json"
atoms = sorted({n.split(":", 1)[1].partition("@")[0] for n in Path("sim_verifiers.txt").read_text().split()})

# pick the verifiers (a different random seed for each verifier atom, such that order doesn't matter)
picked = [{"v": f"judge:{a}" + ("" if t == 0.5 else f"@{t:g}"), "atom": a, "tau": t}
            for a in atoms for t in [random.Random(f"{seed}:{a}").choice(TAUS)]]
selected = [x["v"] for x in picked]
how = f"one-random-tau-per-atom-seed{seed}"

# if already exists and we write different verifiers we have a problem
if OUT.exists() and set(json.load(open(OUT))["arms"]) != set(selected):
    raise SystemExit(f"REFUSING: {OUT} registers different verifiers.")


OUT.write_text(json.dumps(
    {"experiment": cfg.experiment, 
     "theta0": theta0,
     "judge_selection": how,
     "seed": seed,
     "n_atoms": len(atoms),
     "taus": list(TAUS),
     "verifiers": picked, "arms": selected}, indent=2) + "\n")

print(f"{cfg.experiment}: theta0 {theta0:.4f}")
print(f"  |  {how}\n")
for x in picked:
    print(f"   {x['v']:34}" + (f"tau={x['tau']:g}" if "tau" in x else ""))
print(f"\n{len(selected)} verifiers -> {OUT}")
