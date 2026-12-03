"""scripts/04_simulate.py with a control kernel in place of K = Z Z', from the repo root:

  python ablations/kernel_controls/simulate.py --config <pair> --kernel <kind> [04_simulate.py's arguments]

shuffle<seed>  each prompt's rows of Z permuted: the gradients no longer belong to their completions
block          K without its cross-prompt entries
scalar         c I, c the mean of diag(K)
Writes 04_simulate.py's output with the kernel in the name: simulate_pred_<...>_<mode>_<kind>_eta<...>.json
"""
import importlib.util
import sys
from pathlib import Path

import torch

from errverif import sim

i = sys.argv.index("--kernel")
KIND = sys.argv[i + 1]
del sys.argv[i:i + 2]
PAPER = Path(__file__).resolve().parents[2] / "scripts/04_simulate.py"
spec = importlib.util.spec_from_file_location("simulate", PAPER)
paper = importlib.util.module_from_spec(spec)
spec.loader.exec_module(paper)


class Shuffled:
    def __init__(self, K, p):
        self.K, self.p, self.inv = K, p, torch.argsort(p)

    def to(self, *args, **kwargs):
        return self

    def __matmul__(self, a):
        return (self.K @ a[self.inv])[self.p]


class Block:
    def __init__(self, G, rows):
        self.G, self.rows = G, rows.reshape(-1).to(G.device)

    def to(self, *args, **kwargs):
        return self

    def __matmul__(self, a):
        P, m, _ = self.G.shape
        out = torch.empty_like(a)
        out[self.rows] = torch.bmm(self.G, a[self.rows].reshape(P, m, -1)).reshape(P * m, -1)
        return out


class Diagonal:
    def __init__(self, d):
        self.d = d.unsqueeze(1)

    def to(self, *args, **kwargs):
        return self

    def __matmul__(self, a):
        return self.d * a


def control(K, rows, dev):
    P, m = rows.shape
    if KIND.startswith("shuffle"):
        order = torch.rand(P, m, generator=torch.Generator().manual_seed(int(KIND[7:]))).argsort(1)
        p = torch.empty(P * m, dtype=torch.long)
        p[rows.reshape(-1)] = rows.gather(1, order).reshape(-1)
        return Shuffled(K, p.to(dev))
    starts = torch.tensor([0] + [b.shape[0] for b in K.blocks]).cumsum(0)
    G = []
    for q in rows.split(32):  # the Gram matrices of 32 prompts at a time
        idx = q.reshape(-1)
        blk = torch.searchsorted(starts, idx, right=True) - 1
        Zq = torch.empty(len(idx), K.blocks[0].shape[1], device=dev)
        for j, b in enumerate(K.blocks):
            sel = (blk == j).nonzero().squeeze(1)
            if len(sel):
                Zq[sel.to(dev)] = b[(idx[sel] - starts[j]).to(b.device)].to(dev, torch.float32)
        Zq = Zq.reshape(len(q), m, -1)
        G.append(torch.bmm(Zq, Zq.transpose(1, 2)))
    G = torch.cat(G)
    d = torch.empty(P * m, device=dev)
    d[rows.reshape(-1).to(dev)] = torch.diagonal(G, dim1=1, dim2=2).reshape(-1)
    return {"block": lambda: Block(G, rows), "scalar": lambda: Diagonal(torch.full_like(d, d.mean()))}[KIND]()


simulate, sim_path = sim.simulate, paper._sim_path


def controlled(K, reward, correct, gid, n_groups, *args, **kwargs):
    rows, _ = sim._group_rows(gid.cpu(), n_groups)
    return simulate(control(K, rows, reward.device), reward, correct, gid, n_groups, *args, **kwargs)


sim.simulate = controlled
paper._sim_path = lambda cfg, *, mode, **kwargs: sim_path(cfg, mode=f"{mode}_{KIND}", **kwargs)
paper.main()
