"""Launch a verl GRPO run for one (experiment, verifier).
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from dataclasses import asdict
from pathlib import Path

import datasets

from errverif.banks import bank_paths
from errverif.config import ExperimentConfig, cli_spec, load_config
from errverif.data import (build_task_set, max_prompt_tokens, NEUTRAL_CHAT_TEMPLATE,TaskSet)
from errverif.judge import JUDGES, TOP_K, judge_max_len

WANDB_PROJECT = os.environ.get("WANDB_PROJECT", "errverif-math7b") 
JUDGE_PORT = int(os.environ.get("ERRVERIF_JUDGE_PORT", "18000"))            # port for the llm judge
JUDGE_READY_TIMEOUT_S = 900                                                 # timeout if the judge is not setup after this time

# take config and write the training set to disk, returning the TaskSet
def write_parquet(cfg: ExperimentConfig, out: Path) -> TaskSet:
    out.mkdir(parents=True, exist_ok=True)
    n_train = cfg.train_prompts or cfg.bank_prompts
    task = build_task_set(n_train, cfg.bank_seed, cfg)

    # the bank must be a prefix of the training prompts, else the kernel covers a different set
    jsonl, _ = bank_paths(cfg)

    if jsonl.exists():
        # group by prompt_idx, 
       
        first = {}
        with jsonl.open(encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                first.setdefault(int(r["prompt_idx"]), r["prompt"])
        bank_prompts = [first[i] for i in sorted(first)]
        head = task.prompts[:len(bank_prompts)]
        if bank_prompts != head:
            differ = [i for i, (a, b) in enumerate(zip(bank_prompts, head)) if a != b]
            bad = differ[0] if differ else min(len(bank_prompts), len(head))
            raise SystemExit(
                f"the bank is NOT a prefix of the training prompts (first difference at {bad}). "
                f"The kernel was built over different prompts than training would use.\n"
                f"  bank:    {bank_prompts[bad][:90]!r}\n  derived: {head[bad][:90]!r}")
        regime = "in-bank" if n_train == len(bank_prompts) else f"{len(bank_prompts)}/{n_train} subsample"
        print(f"bank is a prefix of the training set ({regime})")

    rows = [{
        "data_source": cfg.task,
        "prompt": [{"role": "user", "content": p}],
        "ability": cfg.task,
        "reward_model": {"style": "rule", "ground_truth": str(g)},
        "extra_info": {"index": i, "question": p},
    } for i, (p, g) in enumerate(zip(task.prompts, task.golds))]
    datasets.Dataset.from_list(rows).to_parquet(str(out / "train.parquet"))            # bank prompts, or a superset
    datasets.Dataset.from_list(rows[:cfg.val_prompts]).to_parquet(str(out / "val.parquet"))   # first fold, in bank
    return task


def overrides(cfg, data_dir: Path, run_dir: Path, n_gpus: int, max_prompt_len: int) -> list[str]:

    reward = Path(__file__).resolve().parents[1] / "errverif" / "verl_reward.py" # path to reward fn
    grad_clip = cfg.train_max_grad_norm or 1e9   # 0.0 is the opt-out, and 1e9 is how verl spells it
    test_freq = max(1, cfg.train_max_steps // 15) # how often to run val

    return [
        # advantage: Dr. GRPO, r - mean(r) of the group without the /std
        "algorithm.adv_estimator=grpo",
        "algorithm.norm_adv_by_std_in_grpo=false",

        # data / batching
        f"data.train_files={data_dir / 'train.parquet'}",
        f"data.val_files={data_dir / 'val.parquet'}",
        f"data.train_batch_size={cfg.train_batch_prompts}",
        f"data.max_prompt_length={max_prompt_len}",                 # computed from the actual prompts
        f"data.max_response_length={cfg.max_completion_tokens}",
        f"data.seed={cfg.train_data_seed}",                         # batch order

        # the bank was generated from the raw prompt and the kernel is built on those rows, so
        # training has to see the same string. verl always applies a chat template
        *([] if cfg.use_chat_template else
          [f'+data.apply_chat_template_kwargs.chat_template="{NEUTRAL_CHAT_TEMPLATE}"']),

        # policy model + optimizer: plain SGD at a constant LR
        f"actor_rollout_ref.model.path={cfg.model_id}",
        f"actor_rollout_ref.actor.optim.lr={cfg.train_learning_rate}",
        "actor_rollout_ref.actor.optim.optimizer=SGD",
        "actor_rollout_ref.actor.optim.weight_decay=0",
        f"actor_rollout_ref.actor.optim.clip_grad={grad_clip}",


        f"actor_rollout_ref.actor.ppo_mini_batch_size={cfg.train_batch_prompts}",
        "actor_rollout_ref.actor.ppo_epochs=1",



        "actor_rollout_ref.actor.use_dynamic_bsz=true",             # length-balanced micro-batches (make it faster)

        # Dr. GRPO's loss: token sum per sequence, mean over the batch's sequences, divided by L_max
        "actor_rollout_ref.actor.loss_agg_mode=seq-mean-token-sum-norm",
        f"actor_rollout_ref.actor.loss_scale_factor={cfg.max_completion_tokens}",

        # rollout. name is a mandatory ??? in verl's config
        "actor_rollout_ref.rollout.name=vllm",

        # TP=1: verl asserts world_size % tp == 0, and the default 2 makes an odd gpu count illegal,
        "actor_rollout_ref.rollout.tensor_model_parallel_size=1",
        "reward.reward_model.rollout.name=vllm",                    # unused, but also a mandatory ???


        f"actor_rollout_ref.rollout.n={cfg.train_num_generations}",
        f"actor_rollout_ref.rollout.temperature={cfg.sampling_temperature}",
        f"actor_rollout_ref.rollout.top_p={cfg.sampling_top_p}",

        # size the KV cache to prompt+completion, else vLLM allocates for the model's full context
        f"actor_rollout_ref.rollout.max_model_len={max_prompt_len + cfg.max_completion_tokens}",
        f"actor_rollout_ref.rollout.gpu_memory_utilization={cfg.vllm_gpu_memory_utilization}",

        # validation: sample at the train temperature, 
        "actor_rollout_ref.rollout.val_kwargs.do_sample=true",
        f"actor_rollout_ref.rollout.val_kwargs.temperature={cfg.sampling_temperature}",
        f"actor_rollout_ref.rollout.val_kwargs.top_p={cfg.sampling_top_p}",
        f"actor_rollout_ref.rollout.val_kwargs.n={cfg.val_samples_per_prompt}",

        # our reward fn scores both train and val.
        f"reward.custom_reward_function.path={reward}",
        "reward.custom_reward_function.name=compute_score",
        f"reward.num_workers={cfg.reward_num_workers}",

        # trainer
        f"trainer.total_training_steps={cfg.train_max_steps}",
        f"trainer.total_epochs={cfg.train_max_steps}",
        f"trainer.test_freq={test_freq}",                           #

        # one checkpoint, at the end. verl gates every save on save_freq > 0, so -1 would leave
        f"trainer.save_freq={cfg.train_max_steps}",
        "trainer.resume_mode=disable",                              # always from theta_0, see main()
        f"trainer.n_gpus_per_node={n_gpus}",
        "trainer.nnodes=1",
        f"trainer.default_local_dir={run_dir / 'checkpoints'}",
        f"trainer.rollout_data_dir={run_dir / 'rollouts'}",         # per-step {step}.jsonl
        f"trainer.project_name={WANDB_PROJECT}",
        f"trainer.experiment_name={cfg.experiment}_{run_dir.name}",
    ]


# serve a judge on the last gpu
def serve_judge(verifier: str, n_gpus: int, log: Path, max_len: int):
    atom = verifier.removeprefix("judge:").partition("@")[0]
    if atom not in JUDGES:
        raise SystemExit(f"unknown judge {atom!r}; known: {sorted(JUDGES)}")
    if n_gpus < 2:
        raise SystemExit("a live judge needs >=2 GPUs")

    judge = JUDGES[atom]

    log.parent.mkdir(parents=True, exist_ok=True)

    # mirror errverif.judge.judge_llm
    cmd = ["vllm", "serve", judge.model_path, "--revision", judge.model_revision,
           "--served-model-name", judge.model_path,        # == what live_grade_one sends
           "--host", "127.0.0.1", "--port", str(JUDGE_PORT), "--dtype", "bfloat16",
           "--max-logprobs", str(TOP_K), "--max-model-len", str(max_len),
           "--no-enable-prefix-caching"]

    print(f"judge {atom}: serving {judge.model_path}@{judge.model_revision[:8]} on GPU {n_gpus - 1}, "
          f"port {JUDGE_PORT} -> {log}", flush=True)
    proc = subprocess.Popen(cmd, stdout=log.open("w"), stderr=subprocess.STDOUT,
                            env={**os.environ, "CUDA_VISIBLE_DEVICES": str(n_gpus - 1)})

    # every reward goes through this endpoint, so a server that never comes up must fail the run
    url = f"http://127.0.0.1:{JUDGE_PORT}/v1"
    deadline = time.monotonic() + JUDGE_READY_TIMEOUT_S
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise SystemExit(f"judge server exited with {proc.returncode} before serving")
        try:
            urllib.request.urlopen(f"{url}/models", timeout=5).read()
            print(f"judge ready after {JUDGE_READY_TIMEOUT_S - int(deadline - time.monotonic())}s",
                  flush=True)
            return proc, url, n_gpus - 1
        except Exception:
            time.sleep(5)
    proc.terminate()
    raise SystemExit(f"judge server not ready within {JUDGE_READY_TIMEOUT_S}s")




def main():
    spec, argv = cli_spec(sys.argv[1:])
    cfg = load_config(spec)
    ap = argparse.ArgumentParser()
    ap.add_argument("verifier", nargs="?", default="", help="judge:<atom>[@tau], none = clean run")
    ap.add_argument("--n-gpus", type=int, default=1)
    ap.add_argument("--tag", default="",) # suffix for rundir
    args = ap.parse_args(argv)
    if args.verifier and not args.verifier.startswith("judge:"):
        raise SystemExit(f"the verifier must be judge:<atom>[@tau] or nothing (clean), got {args.verifier!r}")

    run_name = (args.verifier.replace(":", "-") or "clean") + (f"_{args.tag}" if args.tag else "")
    run_dir = cfg.adapters_dir / cfg.experiment / run_name
    data_dir = run_dir / "data"           # per run: concurrent runs never rewrite each other's files
    run_dir.mkdir(parents=True, exist_ok=True)

    for sub in ("checkpoints", "rollouts"):
        if (run_dir / sub).exists():
            print(f"clearing {run_dir / sub}", flush=True)
            shutil.rmtree(run_dir / sub)


    task = write_parquet(cfg, data_dir) # write training set
    max_prompt_len = max_prompt_tokens(cfg, task.prompts)
    # the full config as json (Path -> str, tuple -> list)
    resolved = json.dumps(asdict(cfg), indent=2, default=str)
    (run_dir / "resolved_config.json").write_text(resolved + "\n")
    (run_dir / "config_spec.txt").write_text(spec + "\n")    # what 09 reloads the run's config from


    # the reward workers rebuild the config from the spec, overrides included
    env = {**os.environ, "ERRVERIF_CONFIG": spec, "ERRVERIF_VERIFIER": args.verifier}
    n_train_gpus, judge = args.n_gpus, None

    # we need to launch a judge server on one gpu
    if args.verifier.startswith("judge:"):
        judge, url, n_train_gpus = serve_judge(
            args.verifier, args.n_gpus,
            Path("logs") / f"judge_server_{os.environ.get('SLURM_JOB_ID', 'local')}.out",
            judge_max_len(cfg))

        env["ERRVERIF_JUDGE_URL"] = url
        env["CUDA_VISIBLE_DEVICES"] = ",".join(str(i) for i in range(n_train_gpus))  # judge keeps the last

    # verl's dynamic-bsz balancer splits a step's sequences into equal groups, one per training GPU
    n_seq = cfg.train_batch_prompts * cfg.train_num_generations
    if n_seq % n_train_gpus:
        raise SystemExit(f"{n_seq} sequences per step do not split over {n_train_gpus} training GPUs: "
                         f"make train_batch_prompts a multiple of {n_train_gpus}")

    cmd = [sys.executable, "-m", "verl.trainer.main_ppo",
           *overrides(cfg, data_dir, run_dir, n_train_gpus, max_prompt_len)]
    print("verl:", " ".join(cmd), flush=True)
    try:
        rc = subprocess.run(cmd, env=env).returncode
    finally:
        if judge is not None:
            judge.terminate()
            try:
                judge.wait(timeout=60)
            except subprocess.TimeoutExpired:
                judge.kill()
    sys.exit(rc)


if __name__ == "__main__":
    main()
