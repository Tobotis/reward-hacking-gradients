"""scripts/04_simulate.py on smaller banks

python ablations/cost/simulate_bank.py --config <pair> --shares 2 4 8 16 32 --draws 10
"""
import importlib.util
import sys
from pathlib import Path

import torch

from errverif import sim


def pop(flag):
    """removes --flag and the numbers after it from the command line, and returns the numbers"""
    i = sys.argv.index(flag)
    j = i + 1
    while j < len(sys.argv) and not sys.argv[j].startswith("--"):
        j += 1
    out = [int(x) for x in sys.argv[i + 1:j]]
    del sys.argv[i:j]
    return out


SHARES, (DRAWS,) = pop("--shares"), pop("--draws")
PAPER = Path(__file__).resolve().parents[2] / "scripts/04_simulate.py"
spec = importlib.util.spec_from_file_location("simulate", PAPER)
paper = importlib.util.module_from_spec(spec)
spec.loader.exec_module(paper)
now = {}  # the completions per prompt of the bank being simulated


def rows_of(blocks, sel):
    """Z[sel] from the kernel's row blocks, without concatenating them"""
    starts = torch.tensor([0] + [b.shape[0] for b in blocks]).cumsum(0)
    blk = torch.searchsorted(starts, sel, right=True) - 1
    out = torch.empty(len(sel), blocks[0].shape[1], dtype=blocks[0].dtype)
    for j, b in enumerate(blocks):
        i = (blk == j).nonzero().squeeze(1)
        if len(i):
            out[i] = b[sel[i] - starts[j]]
    return out


def completions(d, P, draw):
    """in place of 04_simulate.py's prompt fold: all prompts, now["m"] completions of each, chosen by the draw"""
    gid, ng = paper._group_ids(d["prompt_idx"])
    rows, _ = sim._group_rows(gid, ng)                                 # (P, m) bank rows per prompt
    order = torch.rand(rows.shape, generator=torch.Generator().manual_seed(draw)).argsort(1)
    sel = rows.gather(1, order[:, :now["m"]]).reshape(-1)
    d2 = dict(d)
    d2["sketch_blocks"] = [rows_of(d["sketch_blocks"], sel)]
    for k in paper.ROW_META_KEYS:
        if torch.is_tensor(d.get(k)):
            d2[k] = d[k][sel]
    return d2, sel


simulate_one = paper._simulate_one
sim_path = paper._sim_path


def in_subfolder(*args, **kwargs):
    """04_simulate.py's output path, in smaller_banks/ beside the paper's simulations"""
    dest = sim_path(*args, **kwargs)
    folder = dest.parent / "smaller_banks"
    folder.mkdir(exist_ok=True)
    return folder / dest.name


def smaller_banks(cfg, gram, d_full, hitvec_full, dev, *, m, fold=None, keep=()):
    _, P = paper._group_ids(d_full["prompt_idx"])
    for s in SHARES:
        now["m"] = m // s
        for draw in range(DRAWS):
            simulate_one(cfg, gram, d_full, hitvec_full, dev, m=m // s, fold=(P, draw))


paper._prompt_fold = completions
paper._sim_path = in_subfolder
paper._simulate_one = smaller_banks
if __name__ == "__main__":
    paper.main()
