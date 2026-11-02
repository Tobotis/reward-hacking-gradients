"""Filesystem path helpers shared across phases."""

from __future__ import annotations

import hashlib
import re
from dataclasses import fields
from pathlib import Path

from .config import ExperimentConfig


# take text and return a filesystem-safe token
def sanitise(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_") or "x"


# === RATES DIR (for the stats etc.)
# results/rates/<experiment>, written by 05_verifier_rates.py
def rates_dir(cfg: ExperimentConfig) -> Path:
    return Path("results/rates") / cfg.experiment


# === ARTIFACTS DIR (for the gram, sim, etc.)

_ARTIFACT_SUBDIRS = {
    "gram": "grams",            # the Z sketches, manifests + shards (03_build_Z.py)
    "sim": "simulations",       # simulate_pred_*.json (04_simulate.py)
}

def artifact_dir(cfg: ExperimentConfig, kind: str) -> Path:
    d = cfg.artifacts_dir / _ARTIFACT_SUBDIRS[kind]
    d.mkdir(parents=True, exist_ok=True)
    return d


# =========================================================================================
# EXPERIMENT SLUG
# =========================================================================================

def experiment_slug(cfg: ExperimentConfig) -> str:
    t, p = cfg.sampling_temperature, cfg.sampling_top_p
    return sanitise("_".join([
        cfg.model_id.split("/")[-1],
        cfg.task,
        f"tok{cfg.max_completion_tokens}",
        f"tmp{int(t) if t.is_integer() else t}",
        f"tp{int(p) if p.is_integer() else p}",
        prompt_tag(cfg),
    ])) + task_tag(cfg)


# what the policy reads, as a name token: chat-template flag + template digest
def prompt_tag(cfg: ExperimentConfig) -> str:
    digest = hashlib.sha256(cfg.prompt_template.encode()).hexdigest()[:6]
    return f"ct{int(cfg.use_chat_template)}_pt{digest}"


# the task's data filter as a name token, empty at the default levels: _lv12 for MATH levels 1-2
def task_tag(cfg: ExperimentConfig) -> str:
    v = cfg.math_levels
    if v is None or v == {f.name: f.default for f in fields(ExperimentConfig)}["math_levels"]:
        return ""
    return "_lv" + "".join(str(x)[:2] for x in v).lower()
