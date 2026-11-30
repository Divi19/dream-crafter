"""Helpers for Step 7 job scripts run by the Colab GPU worker (notebooks/colab/step7_worker.py).

A job is a plain script jobs/step7/NN_name.py; the worker runs it in its own process with HF_WRITE_TOKEN set.
At its end a job calls mark_done(name) so the worker (and later sessions) skip it."""

from __future__ import annotations

import io
import json
import os
from pathlib import Path

HF_RUNS = "Divi19/dream-crafter-runs"
AREA = "07_proof"


def token() -> str:
    return os.environ["HF_WRITE_TOKEN"]


def upload_file(local: str | Path, remote: str, msg: str | None = None) -> None:
    """Upload one file to the runs repo under 07_proof/."""
    from huggingface_hub import HfApi
    HfApi(token=token()).upload_file(path_or_fileobj=str(local), path_in_repo=f"{AREA}/{remote}", repo_id=HF_RUNS,
                                     repo_type="dataset", commit_message=msg or f"{AREA}/{remote}")


def upload_json(obj, remote: str) -> None:
    from huggingface_hub import HfApi
    data = io.BytesIO(json.dumps(obj, indent=1).encode())
    HfApi(token=token()).upload_file(path_or_fileobj=data, path_in_repo=f"{AREA}/{remote}", repo_id=HF_RUNS,
                                     repo_type="dataset", commit_message=f"{AREA}/{remote}")


def mark_done(name: str) -> None:
    upload_json({"done": True}, f"_done/{name}")


def download(remote: str) -> str:
    """A file from the runs repo (path relative to the repo root, e.g. '06_memory/mem_v2/weights_5000.pt')."""
    from huggingface_hub import hf_hub_download
    return hf_hub_download(HF_RUNS, remote, repo_type="dataset", token=token())


class Log:
    """print + a log file mirrored to 07_proof/logs/<name>.log at most every `every` seconds (and on flush())."""

    def __init__(self, name: str, every: float = 600):
        import time
        self.name, self.every, self.path = name, every, Path(f"/content/logs/{name}.log")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.last = time.time()

    def __call__(self, msg: str) -> None:
        import time
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        with open(self.path, "a") as f:
            f.write(line + "\n")
        if time.time() - self.last > self.every:
            self.flush()

    def flush(self) -> None:
        import time
        try:
            upload_file(self.path, f"logs/{self.name}.log")
        except Exception as e:                      # a failed upload never stops a run
            print(f"log upload failed: {e}", flush=True)
        self.last = time.time()


def chosen_sampler_steps(log=print, tolerance: float = 0.02) -> int:
    """Denoising steps for imagination: the fewest whose 10-step terrain accuracy is within `tolerance` of 3 steps,
    from job 10's 07_proof/07b/dream_checks.json; 3 if that file is missing."""
    try:
        chk = json.load(open(download(f"{AREA}/07b/dream_checks.json")))["sampler_steps"]
        ref = chk["3"]["h10_tiles"]
        steps = min(int(s) for s, v in chk.items() if v["h10_tiles"] >= ref - tolerance)
    except Exception as e:
        log(f"no dream_checks.json ({e}); using 3 denoising steps")
        steps = 3
    log(f"imagination uses {steps} denoising step(s)")
    return steps


def best_scoreboard(sb, log=print):
    """Swap in job 15's fine-tuned scoreboard if it catches more achievement rewards without more false rewards."""
    import torch
    try:
        chk = json.load(open(download(f"{AREA}/07b/scoreboard_v2.json")))
        b, a = chk["before"], chk["after"]
        better = (a["achievement_recall_at_0.5"] > b["achievement_recall_at_0.5"]
                  and a["false_reward_rate_at_0.5"] <= max(2 * b["false_reward_rate_at_0.5"], 0.005))
        if better:
            sb.load_state_dict(torch.load(download(f"{AREA}/07b/scoreboard_v2.pt"), map_location="cuda"))
            log(f"scoreboard v2: reward recall {b['achievement_recall_at_0.5']:.2f} -> {a['achievement_recall_at_0.5']:.2f}")
        else:
            log("scoreboard v2 not better; keeping the original")
    except Exception as e:
        log(f"no scoreboard v2 ({e}); keeping the original")
    return sb
