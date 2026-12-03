"""
How many oracle labels the simulation's prediction needs.
"""
import csv
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import torch
from scipy import stats

warnings.simplefilter("ignore", stats.ConstantInputWarning)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESULTS = ROOT / "results"
SIMS = ROOT / "artifacts" / "simulations"
sys.path.insert(0, str(ROOT / "paper_plots"))
from table_main import CELLS, values                                # noqa: E402

NAMES = {pair: name for pair, (name, _, _) in CELLS.items()}
SHARES = (0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5)  # of one oracle training run, those below the bank
DRAWS = 50
EVERY = 5
READOUTS = ("endpoint", "step 20", "peak")
BASELINES = ("J", "precision")


def load(path):
    return json.loads(Path(path).read_text())


# each verifier's endpoint and the peak horizon, both capped at the trajectory's last point
def readout_steps(pair, v):
    last = len(v["trajectories"][v["arms"][0]]) - 1
    end = [min(v["index"][a], last) for a in v["arms"]]
    top = min(CELLS[pair][2], last)
    return end, top


# get the number of labels and oracle run uses
def oracle_run(pair):
    runs = load(RESULTS / "train_wandb" / f"{pair}.json")["runs"]
    n = {r["settings"]["batch"] * r["settings"]["group_size"] * r["settings"]["steps"] for r in runs}
    assert len(n) == 1
    return n.pop()


# get the .npy file (the policy in each simulation step)
def kept(pair):
    slug = load(RESULTS / "simulations" / f"{pair}.json")["slug"]
    found = sorted((SIMS / "policy").glob(f"simulate_pred_{slug}_*.policy.npy"))
    return found[0] if found else None

# 
def plan():
    steps = {}
    for pair in NAMES:
        end, top = readout_steps(pair, values(pair))
        peak = range(0, top + 1, EVERY)             # every EVERY-th step up to the peak horizon
        steps[pair] = sorted({*peak, 20, *end})     # the steps the three readouts look at
    (HERE / "steps.json").write_text(json.dumps(steps, indent=1) + "\n")


# get the spearman between two lists
def rho(x, y):
    return float(stats.spearmanr(x, y).statistic)


def draw(rng, q, n):
    """n labels spread evenly over the prompts, each a completion drawn from the prompt's row of q (P, m)"""
    P, m = q.shape
    per = np.full(P, n // P)
    per[rng.choice(P, n % P, replace=False)] += 1   # one more label for n % P random prompts
    prompts = np.repeat(np.arange(P), per)
    # inverse CDF for all labels in one search: shifted by i, row i of the CDF lies between i and i + 1
    cdf = np.cumsum(q, 1) + np.arange(P)[:, None]
    u = prompts + rng.random(n)
    flat = np.searchsorted(cdf.ravel(), u, side="right")
    completions = np.minimum(flat - prompts * m, m - 1)    # rounding can leave the row's CDF ending below u
    return prompts, completions, per


def j_and_precision(y, R):
    """per verifier, from labels y (n,) and verdicts R (n, verifiers)"""
    tp, fp = (R & y[:, None]).sum(0), (R & ~y[:, None]).sum(0)    # accepted and correct, accepted and wrong
    j = tp / max(y.sum(), 1) - fp / max((~y).sum(), 1)            # true minus false positive rate
    return j, tp / np.maximum(tp + fp, 1)


def policy(logp, cols, s):
    """(P, m, V) probabilities at kept step s, of the verifiers in cols"""
    logp_s = np.asarray(logp[s])[..., cols]
    return np.exp(logp_s.astype(np.float32))


def readouts(U, at):
    """(S, V) accuracy at the kept steps -> each readout's score per verifier, (V,), read at the kept steps in at"""
    each = np.arange(U.shape[1])
    return {
        "endpoint": U[at["endpoint"], each],        # each verifier at its own endpoint
        "step 20": U[at["step 20"]],
        "peak": U[at["peak"]].max(0),
    }


def analyse(pair, rng):
    # tab:main's verifiers, their accuracy after RL, and their simulated accuracy at every simulation step
    v = values(pair)
    arms = v["arms"]
    V = len(arms)
    acc = v["y"]                                                # (V,)
    traj = np.array([v["trajectories"][a] for a in arms])       # (V, simulation steps)

    # the bank: the oracle's label and each verifier's verdict on every completion, and the policy at the kept steps
    npy = kept(pair)
    z = np.load(npy.with_suffix(".npz"))
    verifiers = list(z["verifiers"])
    cols = [verifiers.index(a) for a in arms]                   # tab:main's verifiers among all kept ones
    y = z["correct"]                                            # (P, m), oracle labels
    R = z["accept"][..., cols]                                  # (P, m, V), verdicts
    steps = list(z["steps"])                                    # the kept simulation steps
    logp = np.load(npy, mmap_mode="r")                          # (S, P, m, all verifiers), log-probabilities
    S, P, m = logp.shape[:3]                                    # kept steps, prompts, completions per prompt

    # the kept steps each readout reads, as indices into steps
    end, top = readout_steps(pair, v)
    at = {
        "endpoint": np.array([steps.index(t) for t in end]),    # (V,), each verifier's own
        "step 20": steps.index(20),
        "peak": [i for i, t in enumerate(steps) if t % EVERY == 0 and t <= top],
    }

    # U (S, V), the simulated accuracy from all labels; and each readout's proposal q (P, m), the distribution its
    # labels are drawn from: the policies the readout reads, averaged over verifiers (and over the peak's steps)
    U = np.zeros((S, V))
    mix = {k: np.zeros((P, m)) for k in READOUTS}
    for s in range(S):
        p = policy(logp, cols, s)                               # (P, m, V)
        U[s] = (p * y[..., None]).sum(1).mean(0)
        ends_here = at["endpoint"] == s                         # (V,), the verifiers whose endpoint is s
        mix["endpoint"] += p[..., ends_here].sum(2) / V
        if s == at["step 20"]:
            mix["step 20"] += p.mean(2)
        if s in at["peak"]:
            mix["peak"] += p.mean(2) / len(at["peak"])
    q = {k: mix[k] / mix[k].sum(1, keepdims=True) for k in READOUTS}     # the rows sum to 1 up to rounding
    assert np.abs(U - traj[:, steps].T).max() < 1e-3, "the kept policy is not the paper's simulation"

    # rank correlation with accuracy after RL, from all labels
    full = {k: rho(u, acc) for k, u in readouts(U, at).items()}
    j, precision = j_and_precision(y.ravel(), R.reshape(-1, V))
    full["J"] = rho(j, acc)
    full["precision"] = rho(precision, acc)

    # the label budgets: the shares of one oracle training run's labels that are fewer than the bank's
    labels_per_run = oracle_run(pair)
    labels_in_bank = P * m
    shares = [f for f in SHARES if f * labels_per_run < labels_in_bank]

    # importance sampling: labels come from q but U averages over the policy p, so a correct label (prompt, c) counts
    # p(c) / q(c), averaged over the prompt's labels and over the prompts with labels, which makes E unbiased for U.
    # only p depends on the step and verifier, so the rest, 1 / (labelled * per * q), goes into a sparse W once
    # and E = W @ policy gives every step and verifier in one product

    # draw every label set DRAWS times from its readout's q; W's entries, one per correct label (a wrong one adds 0)
    label_sets = [(k, f) for k in READOUTS for f in shares]
    entry_row, entry_col, entry_weight = [], [], []
    for i, (k, f) in enumerate(label_sets):
        for d in range(DRAWS):
            prompts, c, per = draw(rng, q[k], round(f * labels_per_run))
            correct = y[prompts, c]                             # (n,)
            labelled = (per > 0).sum()                          # prompts with at least one label
            w = 1 / (labelled * per[prompts] * q[k][prompts, c])    # (n,)
            entry_row.append(np.full(correct.sum(), i * DRAWS + d))
            entry_col.append((prompts * m + c)[correct])        # the completion's index in the flat bank
            entry_weight.append(w[correct])

    # W (label sets x DRAWS, P * m), sparse; a completion drawn twice in a draw counts twice
    index = np.stack([np.concatenate(entry_row), np.concatenate(entry_col)])
    weight = np.concatenate(entry_weight)
    shape = (len(label_sets) * DRAWS, P * m)
    W = torch.sparse_coo_tensor(torch.from_numpy(index), torch.from_numpy(weight), shape, check_invariants=True)
    W = W.coalesce().float()

    # E (label sets, DRAWS, S, V), each draw's estimate of U, a step at a time
    E = np.zeros((len(label_sets) * DRAWS, S, V), np.float32)
    for s in range(S):
        p = policy(logp, cols, s).reshape(P * m, V)
        estimate = torch.sparse.mm(W, torch.from_numpy(p))     # (label sets x DRAWS, V)
        E[:, s] = estimate.numpy()
    E = E.reshape(len(label_sets), DRAWS, S, V)

    # each draw's rank correlation with accuracy after RL: (readout or baseline, share) -> DRAWS values
    rhos = {}
    for i, (k, f) in enumerate(label_sets):
        rhos[k, f] = []
        for E_draw in E[i]:                                     # (S, V)
            score = readouts(E_draw, at)[k]                     # (V,)
            rhos[k, f].append(rho(score, acc))

    # J and precision from as many labels, drawn uniformly over the bank
    uniform = np.full((P, m), 1 / m)
    for f in shares:
        rhos["J", f] = []
        rhos["precision", f] = []
        for _ in range(DRAWS):
            prompts, c, _ = draw(rng, uniform, round(f * labels_per_run))
            j, precision = j_and_precision(y[prompts, c], R[prompts, c])
            rhos["J", f].append(rho(j, acc))
            rhos["precision", f].append(rho(precision, acc))

    # one row per readout and budget
    rows = []
    for k in READOUTS + BASELINES:
        curve = [(f, rhos[k, f]) for f in shares]
        curve.append((labels_in_bank / labels_per_run, [full[k]]))     # the whole bank, all labels
        for f, sample in curve:
            lo, med, hi = np.nanpercentile(sample, [5, 50, 95])
            row = dict(
                pair=pair,
                readout=k,
                share=f,
                labels=round(f * labels_per_run),
                median=med,
                p5=lo,
                p95=hi,
                all_labels=full[k],
                oracle_run=labels_per_run,
                bank=labels_in_bank,
            )
            rows.append(row)
    print(f"{NAMES[pair]}: peak with all labels, every {EVERY}th step {full['peak']:+.3f}, "
          f"every step (tab:main) {v['rho']['simulation (peak)']:+.3f}")
    return rows


def main():
    rows = []
    for pair in NAMES:
        if not kept(pair):
            print(f"{NAMES[pair]}: no kept policy in artifacts/simulations/policy, skipped")
            continue
        new = analyse(pair, np.random.default_rng(0))
        rows += new
        # the medians, a line per readout and a column per budget
        shares = [r["share"] for r in new if r["readout"] == READOUTS[0]]
        print(f"{NAMES[pair]}, labels in oracle runs (one run {new[0]['oracle_run']} labels; the last is the bank)")
        print(" " * 12 + "".join(f"{f:>7.3g}" for f in shares), flush=True)
        for k in READOUTS + BASELINES:
            medians = [r["median"] for r in new if r["readout"] == k]
            print(f"  {k:10}" + "".join(f"{v:+7.3f}" for v in medians), flush=True)
    rounded = [{k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()} for r in rows]
    
    with open(HERE / "table.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rounded[0].keys())
        w.writeheader()
        w.writerows(rounded)


if __name__ == "__main__":
    if sys.argv[1:] == ["plan"]:
        plan() # writes the steps.json with all the steps to readout as different levels 
    else:
        main()
