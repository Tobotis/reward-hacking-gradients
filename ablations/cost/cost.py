"""App. F.9: GPU-hours of a prediction against early RL of the same Spearman correlation, from the jobs in measured/.
Writes cost_by_stage.csv (the table) and pareto.csv (the figure's points) and prints the numbers of the text.

  uv run python ablations/cost/cost.py          then  plot_cost.py
"""
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
MEASURED = HERE / "measured"
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "paper_plots"))
from table_main import CELLS, values  # noqa: E402

POOL = 126                          # the verifiers a prediction is for: 7 judge models x 3 templates x 6 thresholds
SHARES = (1, 2, 4, 8, 16, 32)       # banks keeping 1/s of each prompt's completions
DRAWS = 100                         # random subsets for J and precision on a smaller bank
STAGES = ("bank", "judge", "kernel", "simulation")
PREDICTION_GPU = {"math_qwen25_7b_sgd_drgrpo": "GH200", "math_qwen25_1_5b": "GH200",
                  "math_llama31_8b_base_bs120": "GH200", "mbpp_qwen25_coder_1_5b": "GH200",
                  "mbpp_qwen25_coder_7b": "A100"}
LAYERS = {"math_qwen25_7b_sgd_drgrpo": 28, "math_qwen25_1_5b": 28, "math_llama31_8b_base_bs120": 32,
          "mbpp_qwen25_coder_1_5b": 28, "mbpp_qwen25_coder_7b": 28}   # transformer layers of each pair's model
BUCKETS = 2048     # CountSketch buckets per layer, and for the remaining parameters (App. F.5)
READOUT = {"endpoint": "simulation (endpoint)", "step 20": "simulation (step 20)", "peak": "simulation (peak)"}
KEPT = ROOT / "artifacts/simulations"
gen = torch.Generator().manual_seed(11)
setting = lambda s: "whole bank" if s == 1 else f"1/{s} of M"   # a bank keeping 1/s of the completions, as in pareto.csv

# ---- 1. the prediction's GPU-hours per stage --------------------------------------------------------------------
records = [r for f in ("compute_effort.csv", "compute_effort_coder7b.csv") for r in csv.DictReader(open(MEASURED / f))]
gpu_h = defaultdict(lambda: dict.fromkeys(STAGES, 0.0))     # pair -> stage -> GPU-hours counted
for r in records:
    gpu_h[r["pair"]][r["stage"]] += float(r["gpu_h"])
PAIRS = list(gpu_h)
SIM = {c: json.loads((ROOT / "results/simulations" / f"{c}.json").read_text()) for c in PAIRS}

# ---- 2. one training run, and early RL to step t ---------------------------------------------------------------
slurm = {r["job"]: float(r["wall_s"]) for r in csv.DictReader(open(MEASURED / "training_jobs.csv"))}
runtimes = json.loads((MEASURED / "runtimes.json").read_text())
on_slurm = [r for c in PAIRS for r in runtimes[c] if r["slurm_job"]]
OUTSIDE_S = float(np.mean([slurm[r["slurm_job"]] - r["runtime"] for r in on_slurm]))
outside = lambda run: slurm[run["slurm_job"]] - run["runtime"] if run["slurm_job"] else OUTSIDE_S   # off W&B's clock
whole_run = lambda run: (outside(run) + run["runtime"]) * run["gpus"] / 3600                       # GPU-hours
REFERENCE = {c: [r for r in runtimes[c] if PREDICTION_GPU[c] in r["gpu"]] or runtimes[c] for c in PAIRS}
ONE_RUN = {c: float(np.mean([whole_run(r) for r in REFERENCE[c]])) for c in PAIRS}
TRAINED_ON = {c: ", ".join(sorted({r["gpu"].split()[1].split("-")[0] for r in REFERENCE[c]})) for c in PAIRS}


def early_rl(run, t, reads_validation):
    """GPU-hours a run needs to be read at step t; a run that ended before t counts to its end"""
    trained = {int(s): x for s, x in run["steps"].items()}
    seconds = outside(run) + run["start"] + trained[min(t, max(trained))]   # the start holds a validation pass
    if not reads_validation:
        seconds -= run["validation"] / run["passes"]            # not needed: taken as long as the run's average pass
    return seconds * run["gpus"] / 3600


def reached(curves):
    """the steps every curve has or has ended before"""
    return sorted(t for t in set().union(*curves) if all(t in x or t > max(x) for x in curves))


# ---- 3. the points of the figure: compute (GPU-hours for the pool) against Spearman with the outcome ------------
def rho(p, y):
    return 0.0 if np.ptp(p) == 0 else float(spearmanr(p, y).statistic)


def early_readings(c, v):
    """step -> each verifier's measured accuracy at that step, a run that has ended read at its end"""
    if c.startswith("math"):
        runs = {r["arm"]: r for r in json.loads((ROOT / "results/val_wandb" / f"{c}.json").read_text())["runs"]}
        curves = [{s: o for s, o, _ in runs[a]["val_curve"]} | {v["index"][a]: y} for a, y in zip(v["arms"], v["y"])]
    else:
        folder = ROOT / "results/rollout_oracle" / c
        curves = [{int(s): x["oracle"] for s, x in json.loads((folder / f"{a.replace(':', '-')}.json").read_text())["steps"].items()}
                  for a in v["arms"]]
    return {t: np.array([x[t] if t in x else x[max(x)] for x in curves]) for t in reached(curves)}


def smaller_banks(c, v):
    """1/s -> readout -> (draws, verifiers) simulated accuracy, from the smaller banks of simulate_bank.py"""
    out = defaultdict(lambda: defaultdict(list))
    for f in (KEPT / "smaller_banks").glob(f"simulate_pred_{SIM[c]['slug']}_*_p{SIM[c]['bank_prompts']}m*f*s0_*.json"):
        s = SIM[c]["bank_samples"] // int(re.search(r"_p\d+m(\d+)f\d+s0_", f.name)[1])
        traj = json.loads(f.read_text())["trajectories"]
        x = [traj[a]["seeds"]["0"]["oracle"] for a in v["arms"]]
        out[s]["endpoint"].append([t[min(v["index"][a], len(t) - 1)] for t, a in zip(x, v["arms"])])
        out[s]["step 20"].append([t[20] for t in x])
        out[s]["peak"].append([max(t[:CELLS[c][2] + 1]) for t in x])
    return {s: {k: np.array(r) for k, r in d.items()} for s, d in out.items()}


def statistics(c, v):
    """1/s -> J and precision, over random draws of 1/s of each prompt's completions"""
    kept = sorted((KEPT / "policy").glob(f"simulate_pred_{SIM[c]['slug']}_*.policy.npz"))
    assert len(kept) == 1, kept
    z = np.load(kept[0])
    P, m, _ = z["accept"].shape
    R = torch.from_numpy(z["accept"].reshape(P * m, -1)[:, [list(z["verifiers"]).index(a) for a in v["arms"]]]).float()
    correct = torch.from_numpy(z["correct"].reshape(-1, 1)).float()
    rows = torch.arange(P * m).view(P, m)
    out = {}
    for s in (*SHARES[1:], 64):
        j, prec = [], []
        for _ in range(DRAWS):
            sel = rows.gather(1, torch.rand(rows.shape, generator=gen).argsort(1)[:, : m // s]).reshape(-1)
            r, k = R[sel], correct[sel]
            tp, fp = (r * k).sum(0), (r * (1 - k)).sum(0)
            j.append(rho((tp / k.sum() - fp / (1 - k).sum()).numpy(), v["y"]))
            prec.append(rho((tp / (tp + fp).clamp_min(1)).numpy(), v["y"]))
        out[s] = {"J": j, "precision": prec}
    return out


def points(c):
    v = values(c)
    g = gpu_h[c]
    prediction = g["bank"] + g["judge"] + g["kernel"] + g["simulation"]
    statistic = g["bank"] + g["judge"]                      # J and precision need no gradients and no simulation
    pts = []

    def add(method, label, compute, q, sd=0.0):
        pts.append(dict(pair=c, method=method, setting=label, gpu_h=compute, rho=q, sd=sd))

    banks = smaller_banks(c, v)
    for s in SHARES:
        for name, key in READOUT.items():
            if s == 1:
                add(f"simulation, {name}", setting(s), prediction, v["rho"][key])
            elif name in banks.get(s, {}):
                r = [rho(p, v["y"]) for p in banks[s][name]]
                add(f"simulation, {name}", setting(s), prediction / s, float(np.mean(r)), float(np.std(r, ddof=1)))
    add("J", "whole bank", statistic, v["rho"]["Youden's J"])
    add("precision", "whole bank", statistic, v["rho"]["precision"])
    for s, q in statistics(c, v).items():
        for name, r in q.items():
            add(name, setting(s), statistic / s, float(np.mean(r)), float(np.std(r, ddof=1)))
    early = early_readings(c, v)
    trained = reached([{int(s) for s in r["steps"]} for r in REFERENCE[c]])
    for t in sorted(set(early) & set(trained)):
        if c.startswith("math") or t % 10 == 0:         # MBPP+ is graded at every step; read at every 10th
            cost = float(np.mean([early_rl(r, t, reads_validation=c.startswith("math")) for r in REFERENCE[c]]))
            add("early RL", f"step {t}", POOL * cost, rho(early[t], v["y"]))
    return pts


by_pair = {c: points(c) for c in PAIRS}

# ---- 4. the pool size above which the simulation costs less than early RL of the same Spearman, peak readout ----
# Between two readings of early RL (every 10 to 20 steps) its Spearman and its cost are taken as linear; it matches the
# simulation where its Spearman first reaches the simulation's. The bank and the gradients are paid once per pair; a
# judge pass serves six thresholds, so a verifier costs a sixth of a pass and its simulation. Banks: the whole bank,
# and 64 completions per prompt in every pair (an eighth of a bank of 512, a quarter of one of 256).
SMALL = {c: SIM[c]["bank_samples"] // 64 for c in PAIRS}           # the share s of the bank that keeps 64 per prompt
breaks = []
for c, pts in by_pair.items():
    g = gpu_h[c]
    readings = sorted((int(p["setting"].split()[1]), p["gpu_h"] / POOL, p["rho"]) for p in pts if p["method"] == "early RL")
    peak = {p["setting"]: p["rho"] for p in pts if p["method"] == "simulation, peak"}
    for label, s in (("whole bank", 1), ("64 per prompt", SMALL[c])):
        target = peak[setting(s)]
        above = [k for k, x in enumerate(readings) if x[2] >= target]
        i = above[0]                                                       # the first reading at or above it
        assert i > 0, c                                                    # so there is one below it to start from
        (s0, c0, q0), (s1, c1, q1) = readings[i - 1], readings[i]
        w = (target - q0) / (q1 - q0)
        cost = c0 + w * (c1 - c0)                                          # early RL's GPU-hours per verifier
        once = (g["bank"] + g["kernel"]) / s
        per_verifier = (g["judge"] + g["simulation"]) / POOL / s
        n = round(once / (cost - per_verifier), 1) if cost > per_verifier else float("inf")
        breaks.append(f"  {c:28} {label:13} once {once:7.2f} GPU-h + {per_verifier:.4f} per verifier; early RL to step "
                      f"{round(s0 + w * (s1 - s0), 1):5} {cost:.3f} per verifier -> {n} verifiers")

# ---- 5. write the tables ---------------------------------------------------------------------------------------
with open(HERE / "cost_by_stage.csv", "w", newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["pair", "gpu", "bank", "judges", "gradients", "simulation", "total", "one_training_run", "training_gpu"])
    for c in PAIRS:
        g = gpu_h[c]
        w.writerow([c, PREDICTION_GPU[c], *(f"{g[s]:.2f}" for s in STAGES), f"{sum(g.values()):.2f}",
                    f"{ONE_RUN[c]:.2f}", TRAINED_ON[c]])
with open(HERE / "pareto.csv", "w", newline="") as f:
    w = csv.DictWriter(f, ["pair", "method", "setting", "gpu_h", "rho", "sd"], lineterminator="\n")
    w.writeheader()
    for p in (p for pts in by_pair.values() for p in pts):
        w.writerow(p | {"gpu_h": f"{p['gpu_h']:.3f}", "rho": f"{p['rho']:.4f}", "sd": f"{p['sd']:.4f}"})

# ---- 6. the numbers of App. F.9 ---------------------------------------------------------------------------------
print(open(HERE / "cost_by_stage.csv").read())
print(f"five predictions together: {sum(sum(g.values()) for g in gpu_h.values()):.0f} GPU-hours; of Coder-7B's, on H100: "
      f"{sum(float(r['gpu_h']) for r in records if 'H100' in r.get('gpu_model', '')):.2f}")
by_gpu = defaultdict(float)
for c in PAIRS:
    for r in runtimes[c]:
        by_gpu[r["gpu"].split()[1].split("-")[0]] += whole_run(r)
print(f"the paper's {sum(len(runtimes[c]) for c in PAIRS)} training runs: {sum(by_gpu.values()):.0f} GPU-hours ("
      + ", ".join(f"{k} {h:.0f}" for k, h in sorted(by_gpu.items(), key=lambda kv: -kv[1])) + ")")
print("sketched gradients, float32: " + ", ".join(
    f"{c} {d['bank_prompts'] * d['bank_samples'] * BUCKETS * (LAYERS[c] + 1) * 4 / 1e9:.0f} GB" for c, d in SIM.items()))

print("\nmean over the pairs of the Spearman correlation, whole bank and 64 completions per prompt (J and precision on the same bank)")
for method in ("simulation, peak", "J", "precision"):
    whole, small = (np.mean([p["rho"] for c, pts in by_pair.items() for p in pts if p["method"] == method and p["setting"] == setting(s(c))])
                    for s in (lambda c: 1, lambda c: SMALL[c]))
    print(f"  {method:17} {whole:.3f} -> {small:.3f}")

c = "math_qwen25_7b_sgd_drgrpo"
v = values(c)
at = {(p["method"], p["setting"]): p["rho"] for p in by_pair[c]}
print(f"{c}, Spearman with 16 and with all 512 completions per prompt: endpoint {at[('simulation, endpoint', '1/32 of M')]:.3f} and "
      f"{at[('simulation, endpoint', 'whole bank')]:.3f}, peak {at[('simulation, peak', '1/32 of M')]:.3f} and {at[('simulation, peak', 'whole bank')]:.3f}")
judge = np.array([re.match(r"judge:([a-z0-9]+)-", a)[1] for a in v["arms"]])
small = smaller_banks(c, v)[32]["endpoint"].mean(0) - v["y"]
full = v["pred"]["simulation (endpoint)"] - v["y"]
print("  endpoint minus measured accuracy, mean per judge model, with 16 -> 512: "
      + ", ".join(f"{j} {small[judge == j].mean():+.3f} -> {full[judge == j].mean():+.3f}" for j in sorted(set(judge))))

print("\npool size above which the simulation costs less than early RL of the same Spearman, peak readout")
print("\n".join(breaks))
