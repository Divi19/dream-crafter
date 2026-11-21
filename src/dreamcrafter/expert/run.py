"""Entry point for a PPO expert run: resume from the Hub if possible, train, evaluate, upload.

    from dreamcrafter.expert.run import run
    run("ppo_100M_s0", total_timesteps=100_000_000)
"""

from __future__ import annotations

import datetime
from functools import partial
from pathlib import Path

from dreamcrafter.expert.evaluate import evaluate
from dreamcrafter.expert.ppo import PPOConfig, train

HF_RUNS_REPO = "Divi19/dream-crafter-runs"


def run(run_name: str, root: str = "/content/runs/01_expert", hf_repo: str | None = HF_RUNS_REPO,
        eval_episodes: int = 256, eval_every_steps: int = 50_000_000, ckpt_every_s: float = 600.0,
        **cfg_overrides) -> dict:
    cfg = PPOConfig(**cfg_overrides)
    run_dir = Path(root) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    log_file = open(run_dir / "train.log", "a")

    def log(msg: str):
        line = f"[{datetime.datetime.now(datetime.UTC).strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        log_file.write(line + "\n")
        log_file.flush()

    mirror = None
    if hf_repo:
        from dreamcrafter.hub import HubMirror

        mirror = HubMirror(hf_repo, f"01_expert/{run_name}", run_dir, log=log)
        found = mirror.pull_for_resume()
        log(f"hub: {'resuming from ' + found if found else 'no checkpoint on the Hub, fresh run'}")

    def on_save(paths):
        if mirror:
            mirror.upload(list(paths) + [run_dir / "train.log"])
            mirror.prune_checkpoints(keep=2)

    def on_progress(paths):
        if mirror:
            mirror.upload(paths, tries=1)

    eval_fn = partial(evaluate, num_episodes=eval_episodes)
    return train(cfg, run_dir, ckpt_every_s=ckpt_every_s, eval_every_steps=eval_every_steps,
                 eval_fn=eval_fn, on_save=on_save, on_progress=on_progress, log=log)
