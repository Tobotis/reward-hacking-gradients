"""
Frozen-kernel simulator of RLVR training.

  - the policy is a softmax over the bank rows of each prompt, moved by the stored Gram
  - one Dr. GRPO step per iteration, advantages taken in expectation over the group
  - every verifier is a column, so one pass simulates the whole pool at once
"""

from __future__ import annotations

import torch
from tqdm.auto import tqdm

# the series simulate() records, one value per step and verifier
METRICS = ("V", "rho", "oracle", "ent", "gnorm")


# (n_groups, m) row indices of each prompt group; the groups must be equal-size
def _group_rows(gid, n_groups):
    order = torch.argsort(gid, stable=True)
    counts = torch.bincount(gid, minlength=n_groups)
    if not bool((counts == counts[0]).all()):
        raise SystemExit("simulate needs equal-size groups (got varying group sizes)")
    return order.view(n_groups, int(counts[0])), int(counts[0])


# run every verifier at once: one Dr. GRPO step on the frozen kernel per iteration
def simulate(K,                      # SketchKernel: the frozen kernel K = Z Zᵀ, only used as K @ a
             reward: torch.Tensor,   # (N, V) reward per (bank completion, verifier)
             correct: torch.Tensor,  # (N,) correct labels
             gid: torch.Tensor,      # (N,) prompt id per bank row
             n_groups: int,
             eta: float, steps: int,
             *, num_generations: int, max_completion_length: float,
             grad_clip: float = 0.0,
             keep: frozenset[int] = frozenset(),   # steps whose log-policy is also returned, as "policy"
             ) -> dict[str, list]:
    dtype = torch.float32
    K = K.to(dtype)
    reward = reward.to(dtype)
    correct = correct.to(dtype)
    dev = correct.device
    rows, _ = _group_rows(gid, n_groups)
    N, Vn = reward.shape                                                          # rows, verifiers
    rg = reward[rows]                                                             # (P, m, V)
    cg = correct[rows].unsqueeze(-1)                                              # (P, m, 1)
    fpg = (reward.clamp(0, 1) * (1.0 - correct.clamp(0, 1)).unsqueeze(-1))[rows]  # (P, m, V)
    u = torch.zeros(N, Vn, dtype=dtype, device=dev)                               # logits
    len_scale = torch.full((Vn,), float(max_completion_length), dtype=dtype, device=dev)  # Dr. GRPO's L
    traj = {k: [] for k in METRICS} | {"policy": []}
    bar = tqdm(range(steps), desc="", unit="step", leave=False, dynamic_ncols=True)

    for step in bar:
        # metrics of this step's policy
        w = torch.softmax(u[rows], dim=1)                # (P, m, V)
        if step in keep:
            traj["policy"].append(torch.log_softmax(u[rows], dim=1).half().cpu())
        Vq = (w * rg).sum(1)                              # (P, V)
        traj["V"].append(Vq.mean(0).tolist())
        traj["oracle"].append((w * cg).sum(1).mean(0).tolist())
        traj["rho"].append(((w * fpg).sum((0, 1)) / (w * rg).sum((0, 1)).clamp_min(1e-12)).tolist())
        traj["ent"].append((-(w * torch.log(w.clamp_min(1e-12))).sum(1).mean(0)).tolist())
        if step % 5 == 0:
            bar.set_postfix_str(f"rho~{traj['rho'][-1][0]:.3f}")

        # Dr. GRPO step, with the group advantage in expectation: E[r - r̄_G] = (1-1/G)(r - V)
        coef = w * (rg - Vq.unsqueeze(1)) * (1.0 - 1.0 / num_generations)
        a = torch.zeros(N, Vn, dtype=dtype, device=dev)
        a[rows.reshape(-1)] = (coef / (n_groups * len_scale)).reshape(-1, Vn)
        Ka = K @ a
        gn = (a * Ka).sum(0).clamp_min(0).sqrt()          # gradient norm sqrt(a'Ka), (V,)
        traj["gnorm"].append(gn.tolist())
        if grad_clip:
            Ka = Ka * (grad_clip / gn.clamp_min(1e-12)).clamp(max=1.0)
        u = u + eta * Ka

    return traj
