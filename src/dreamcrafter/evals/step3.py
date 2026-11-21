"""Step 3 pipeline, one function per Colab cell. Everything prints progress and uploads results to
the private HF runs repo under 03_referee/<run>/.

    shards_train = load_shards("v0")            # training worlds (dataset v0)
    shards_eval  = load_shards("eval-v0")       # held-out evaluation worlds
    referee, metrics = train_and_test_referee(shards_train, shards_eval, run="referee_v0")
    validation = validate_tests(referee, shards_eval, run="referee_v0")
"""

from __future__ import annotations

import json
import os
import pathlib
import time

import numpy as np

HF_RUNS, HF_DATA = "Divi19/dream-crafter-runs", "Divi19/dream-crafter-data"
WORK = pathlib.Path("/content/runs/03_referee")


def _api():
    from huggingface_hub import HfApi

    return HfApi(token=os.environ["HF_WRITE_TOKEN"])


def upload(paths, run: str):
    api = _api()
    for p in paths:
        p = pathlib.Path(p)
        api.upload_file(path_or_fileobj=str(p), path_in_repo=f"03_referee/{run}/{p.name}", repo_id=HF_RUNS,
                        repo_type="dataset")


def load_shards(version: str) -> list[dict]:
    from huggingface_hub import hf_hub_download

    from dreamcrafter.data.dataset import load_shard

    files = sorted(f for f in _api().list_repo_files(HF_DATA, repo_type="dataset")
                   if f.startswith(f"{version}/shards/") and f.endswith(".npz"))
    shards = [load_shard(hf_hub_download(HF_DATA, f, repo_type="dataset", token=os.environ["HF_WRITE_TOKEN"]))
              for f in files]
    print(f"{version}: {len(shards)} shards, {sum(int(s['length'].sum()) for s in shards):,} steps", flush=True)
    return shards


def train_and_test_referee(shards_train, shards_eval, run: str, train_episodes: int = 2000,
                           test_episodes: int = 300, steps: int = 6000, batch: int = 1024, device: str = "cuda"):
    from dreamcrafter.data.frames import FrameBuffer
    from dreamcrafter.referee.train import evaluate_referee, save_referee, train_referee

    WORK.joinpath(run).mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    train_buf = FrameBuffer.build(shards_train, n_episodes=train_episodes, seed=0)
    test_buf = FrameBuffer.build(shards_eval, n_episodes=test_episodes, seed=1)
    train_buf.batch, test_buf.batch = batch, batch
    print(f"buffers ready in {(time.time() - t0) / 60:.1f} min", flush=True)
    model, history = train_referee(train_buf, steps=steps, device=device, log_every=250,
                                   log=lambda m: print(m, flush=True))
    metrics = evaluate_referee(model, test_buf, n_batches=max(1, len(test_buf) // batch), device=device)
    metrics.update(train_frames=len(train_buf), test_frames=len(test_buf), train_episodes=train_episodes,
                   test_episodes=test_episodes, steps=steps, batch=batch)
    d = WORK / run
    p = save_referee(model, d / "referee.pt", {"run": run, "metrics": metrics})
    (d / "metrics.json").write_text(json.dumps(metrics, indent=1))
    (d / "history.json").write_text(json.dumps(history, indent=1))
    upload([p, p.with_suffix(".json"), d / "metrics.json", d / "history.json"], run)
    print(json.dumps({k: v for k, v in metrics.items()}, indent=1), flush=True)
    return model, metrics


def validate_tests(referee, shards_eval, run: str, context: int = 4, horizon: int = 1000, n_episodes: int = 32,
                   worlds_per: int = 8, per_action: int = 16, device: str = "cuda"):
    """Run the suite on reference models: the oracle should score near the referee's ceiling, and each
    corruption should be caught by the test designed for it."""
    from dreamcrafter.evals.cases import action_cases, episode_cases, out_and_back_cases
    from dreamcrafter.evals.models import CopyLast, Corrupt, Oracle
    from dreamcrafter.evals.suite import run_suite

    shard = shards_eval[0]
    t0 = time.time()
    cases = {"out_and_back": out_and_back_cases(context, worlds_per=worlds_per),
             "episodes": episode_cases(shard, context, horizon=horizon, n=n_episodes),
             "actions": action_cases(shard, context, per_action=per_action)}
    print(f"cases built in {time.time() - t0:.0f}s | long-dream full horizon available: "
          f"{cases['episodes']['full_horizon']}", flush=True)
    results = {}
    for m in [Oracle(), CopyLast(), Corrupt("noise"), Corrupt("melt"), Corrupt("freeze_hud"), Corrupt("diamonds")]:
        r = run_suite(m, referee, cases, device=device)
        results[m.name] = r
        h = r["long_dream"]["horizon"]
        print(f"{m.name:20s} out&back {r['out_and_back']['static_tile_acc']:.3f} | "
              + " | ".join(f"h{k}: tiles {v['static_tile_acc']:.3f} inv {v['inventory_exact']:.2f}" for k, v in h.items())
              + f" | fake diamonds/1k {r['long_dream']['made_up_diamond_tiles_per_1k']:.1f}"
              + f" | actions {r['action_response']['all_correct']:.3f}", flush=True)
    d = WORK / run
    d.mkdir(parents=True, exist_ok=True)
    (d / "suite_validation.json").write_text(json.dumps(results, indent=1, default=float))
    upload([d / "suite_validation.json"], run)
    return results
