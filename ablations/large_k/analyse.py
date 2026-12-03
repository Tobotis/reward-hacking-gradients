"""App. F.5: the simulation with k = 2048 and k = 16384 sketch buckets on the same completions."""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "paper_plots"))
from table_main import values  # noqa: E402

CELL = "math_qwen25_7b_sgd_drgrpo"
# the first 512 completions per prompt of the separately drawn 1024 x 4096 bank, simulated with each sketch width
NAME = "simulate_pred_qwen2_5_7b_math_tok4096_tmp1_tp1_ct0_pt65a959_bank1024x4096_N524288_dr_grpo_gc1_eta0.1_vda2f70.json"
K2048 = ROOT / "ablations/bank_size/chunks" / f"chunk0_{NAME}"
K16384 = HERE / f"k16384_{NAME}"

v = values(CELL)
k2048 = json.loads(K2048.read_text())["trajectories"]
k16384 = json.loads(K16384.read_text())["trajectories"]
for name, read in (("endpoint", lambda o, a: o[min(v["index"][a], len(o) - 1)]), ("step 20", lambda o, a: o[20])):
    lo = np.array([read(k2048[a]["seeds"]["0"]["oracle"], a) for a in v["arms"]])
    hi = np.array([read(k16384[a]["seeds"]["0"]["oracle"], a) for a in v["arms"]])
    print(f"{name:9} rho k=2048 {spearmanr(lo, v['y']).statistic:+.4f}, k=16384 {spearmanr(hi, v['y']).statistic:+.4f}; "
          f"largest change in a predicted accuracy {np.abs(lo - hi).max():.4f}")
