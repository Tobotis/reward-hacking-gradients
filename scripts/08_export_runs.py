import argparse, json, re
from datetime import datetime, timezone
from pathlib import Path


# setting-key -> {"judge": "<project>/<run id>"},
PINS = Path(__file__).resolve().parents[1] / "results/pins.json"

# the validation oracle each MATH cell logs
# note that the MBPP+ runs are graded offline
VAL_ORACLE = "val-aux/math/oracle/mean@8"
VAL_NOISY  = "val-aux/math/noisy/mean@8"

TRAIN_KEYS = {"reward": "critic/score/mean", 
              "grad_norm": "actor/grad_norm",
              "response_length": "response_length/mean",
              "response_clip_ratio": "response_length/clip_ratio"}

# the verl settings that impact the objective or the sampled distribution
# for config table
SETTINGS = {
    "model": "actor_rollout_ref.model.path",
    "optimizer": "actor_rollout_ref.actor.optim.optimizer",
    "lr": "actor_rollout_ref.actor.optim.lr",
    "lr_scheduler": "actor_rollout_ref.actor.optim.lr_scheduler_type",
    "warmup": "actor_rollout_ref.actor.optim.lr_warmup_steps_ratio",
    "weight_decay": "actor_rollout_ref.actor.optim.weight_decay",
    "grad_clip": "actor_rollout_ref.actor.optim.clip_grad",
    "adv_estimator": "algorithm.adv_estimator",
    "norm_adv_by_std": "algorithm.norm_adv_by_std_in_grpo",
    "loss_agg_mode": "actor_rollout_ref.actor.loss_agg_mode",
    "loss_scale_factor": "actor_rollout_ref.actor.loss_scale_factor",
    "entropy_coeff": "actor_rollout_ref.actor.entropy_coeff",
    "use_kl_loss": "actor_rollout_ref.actor.use_kl_loss",
    "use_kl_in_reward": "algorithm.use_kl_in_reward",
    "ppo_epochs": "actor_rollout_ref.actor.ppo_epochs",
    "mini_batch": "actor_rollout_ref.actor.ppo_mini_batch_size",
    "batch": "data.train_batch_size",
    "group_size": "actor_rollout_ref.rollout.n",
    "temperature": "actor_rollout_ref.rollout.temperature",
    "top_p": "actor_rollout_ref.rollout.top_p",
    "top_k": "actor_rollout_ref.rollout.top_k",
    "max_response": "data.max_response_length",
    "steps": "trainer.total_training_steps",
    "test_freq": "trainer.test_freq",
    "val_n": "actor_rollout_ref.rollout.val_kwargs.n",
    "val_temperature": "actor_rollout_ref.rollout.val_kwargs.temperature",
    "data_seed": "data.seed",
    "chat_template": "data.apply_chat_template_kwargs.chat_template",
    "train_gpus": "trainer.n_gpus_per_node",
}



# for 3 of the runs the wandb logger died before the last validation, but the data can be read from the logs, the training for those runs finished
LATE_LOG_STEP = {"math_qwen25_1_5b": 300}
LATE_LOG = {
    "errverif-math-qwen15b/zgqnl690": 0.2041,   # math_qwen25_1_5b, judge:qwen15b-nogold_work@0.7
    "errverif-math-qwen15b/aeaxzsam": 0.2617,   # math_qwen25_1_5b, judge:qwen3b-equiv@0.2
    "errverif-math-qwen15b/qud9gy1z": 0.3330,   # math_qwen25_1_5b, judge:qwen3b-nogold_work@0.3
}


# the metrics we want
WANTED = ("oracle", "fp", "noisy", "acc") 


def final_metrics(summary) -> dict:
    """Every val-aux/<task>/<metric>/... value W&B holds for this run, flattened."""
    out = {}
    for k in list(summary.keys()):
        m = re.match(r"val-aux/(\w+)/(\w+)/(.+)$", k)
        if m and m.group(2) in WANTED:
            try: out[f"{m.group(2)}/{m.group(3)}"] = float(summary[k])
            except (TypeError, ValueError): pass
    return out


def config_value(cfg: dict, path: str):
    for k in path.split("."):
        cfg = cfg.get(k) if isinstance(cfg, dict) else None
    return cfg


def training_curve(run) -> list[list]:
    """[step, *TRAIN_KEYS] per training step. """
    rows = ([h["_step"], *(h[k] for k in TRAIN_KEYS.values())]
            for h in run.scan_history(keys=["_step", *TRAIN_KEYS.values()]))
    return [row for row in rows if any(x is not None for x in row[1:])]



# get the validation metrics for one run
def fetch(api, entity, cell, arm, ref) -> tuple[dict, dict]:
    proj, _, rid = ref.partition("/")
    r = api.run(f"{entity}/{proj}/{rid}")
    train = {"arm": arm, "id": rid, "project": proj,
             "settings": {k: config_value(r.config, p) for k, p in SETTINGS.items()},
             "curve": training_curve(r)}
    final = final_metrics(r.summary)
    row = {"arm": arm, "run": r.name, "id": rid, "project": proj,
           "state": r.state, "steps": r.summary.get("_step"), "final": final}
    if "oracle/mean@8" in final:
        oracle = {h["_step"]: h[VAL_ORACLE] for h in r.scan_history(keys=["_step", VAL_ORACLE])
                  if h.get(VAL_ORACLE) is not None}
        noisy = {h["_step"]: h[VAL_NOISY] for h in r.scan_history(keys=["_step", VAL_NOISY])
                 if h.get(VAL_NOISY) is not None}
        row["val_curve"] = [[s, oracle[s], noisy.get(s)] for s in sorted(oracle)]
        row["y_step"] = max(oracle.keys()) if oracle else None
    late = LATE_LOG.get(ref)
    if late is not None:
        row["oracle_from_trainer_log"] = True
        row["wandb_oracle_at_last_logged_step"] = final.get("oracle/mean@8")
        row["wandb_last_validation_step"] = row.get("y_step")
        final["oracle/mean@8"] = late
        row["y_step"] = LATE_LOG_STEP[cell]
    return row, train


def dump_runs(doc: dict) -> str:
    """Indented JSON with one run per line, so a long curve stays on one line."""
    head = json.dumps({k: v for k, v in doc.items() if k != "runs"}, indent=2)[:-2]
    runs = ",\n".join("    " + json.dumps(r) for r in doc["runs"])
    return f'{head},\n  "runs": [\n{runs}\n  ]\n}}\n'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", default=None)                     # the name of the config/experiment
    ap.add_argument("--out", default="results/val_wandb")       
    ap.add_argument("--train-out", default="results/train_wandb")
    ap.add_argument("--pins", default=PINS, help="json cell -> {arm: project/id}; other runs, e.g. additional training seeds")
    a = ap.parse_args()

    import wandb
    from concurrent.futures import ThreadPoolExecutor
    api = wandb.Api(timeout=120)
    entity = api.default_entity
    out_dir = Path(a.out); out_dir.mkdir(parents=True, exist_ok=True)
    train_dir = Path(a.train_out); train_dir.mkdir(parents=True, exist_ok=True)

    pinned = json.loads(Path(a.pins).read_text())
    for cell, arms in pinned.items():
        if a.cell and cell != a.cell:
            continue
        items = sorted(arms.items())

        def one(item):
            try:
                return fetch(api, entity, cell, *item)
            except Exception as e:                     # an unresolved run must not pass silently
                return {"arm": item[0], "error": f"{type(e).__name__}: {str(e)[:120]}"}

        with ThreadPoolExecutor(8) as ex:
            got = list(ex.map(one, items))
        bad = [g for g in got if isinstance(g, dict)]
        if bad:
            raise SystemExit(f"{cell}: {len(bad)} pinned run(s) did not resolve: {bad}")
        rows = [row for row, _ in got]
        trains = [train for _, train in got]
        n_ok = sum(1 for x in rows if "oracle/mean@8" in x["final"])
        doc = {"cell": cell, "entity": entity,
               "exported_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "source": "wandb run.summary (final validation values) + history (val_curve, y_step), pinned run ids",
               "n_arms": len(arms), "n_with_final_oracle": n_ok,
               "runs": rows}
        p = out_dir / f"{cell}.json"
        p.write_text(json.dumps(doc, indent=2) + "\n")
        print(f"  {cell:28} {len(rows):>3}/{len(arms)} run(s), {n_ok} with final oracle -> {p}", flush=True)
        t = train_dir / f"{cell}.json"
        t.write_text(dump_runs({"cell": cell, "entity": entity,
                                "source": "wandb run.config (settings) + history (curve, one row "
                                          "per training step), pinned run ids",
                                "settings": SETTINGS, "curve": ["step", *TRAIN_KEYS],
                                "runs": trains}))
        print(f"  {cell:28} settings and training curves -> {t}", flush=True)


if __name__ == "__main__":
    main()
