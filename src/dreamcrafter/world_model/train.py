"""Train the dream (denoiser + scoreboard) from a frame cache, with checkpoint/resume and periodic
evaluation with the Step 3 suite. Prints one progress line per log interval (visible notebook cell).

    from dreamcrafter.world_model.train import TrainConfig, train_dream
    train_dream(TrainConfig(run="dream_v0", steps=40_000), cache_dir, eval_fn=..., on_save=...)
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import torch

from dreamcrafter.data.cache import ClipSampler
from dreamcrafter.world_model.model import DreamConfig, DreamDenoiser, load_compatible
from dreamcrafter.world_model.scoreboard import Scoreboard, load_scoreboard


@dataclass
class TrainConfig:
    run: str = "dream_v0"
    steps: int = 40_000
    batch: int = 32
    ar_steps: int = 4                  # autoregressive steps per clip (longer-rollout training)
    lr: float = 1e-4
    sb_lr: float = 3e-4
    warmup: int = 500
    amp: str = "auto"                  # auto: bf16 if supported, else fp16 with loss scaling
    log_every: int = 100
    ckpt_every_s: float = 900.0
    eval_every: int = 5000
    seed: int = 0
    event_frac: float = 0.0            # share of each batch drawn from event clips (data/cache.py ClipSampler)
    init_weights: str = ""             # start from these saved weights (weights_*.pt) instead of from scratch
    prefix: int = 0                    # Step 6: frames before the context that only go into the map memory


def _amp_dtype(mode: str):
    if mode == "off" or not torch.cuda.is_available():
        return None
    if mode in ("bf16", "auto") and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def positions_to_torch(b: dict, device):
    return torch.as_tensor(b["pos"], device=device).long() if "pos" in b else None


def batch_to_torch(b: dict, device):
    frames = torch.as_tensor(b["frames"], device=device).movedim(-1, -3).float() / 127.5 - 1   # [B, L, 3, H, W]
    return (frames, torch.as_tensor(b["action"], device=device).long(), torch.as_tensor(b["state"], device=device).long(),
            torch.as_tensor(b["reward"], device=device).float(), torch.as_tensor(b["done"], device=device))


def train_dream(tc: TrainConfig, cache_dir: str | Path, run_dir: str | Path, dcfg: DreamConfig | None = None,
                device: str = "cuda", eval_fn: Optional[Callable] = None,
                on_save: Optional[Callable[[list], None]] = None, log: Callable[[str], None] = print):
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    dcfg = dcfg or DreamConfig()
    cfg_path = run_dir / "config.json"
    cfg = {"train": asdict(tc), "dream": asdict(dcfg)}
    cosmetic = ("log_every", "ckpt_every_s", "eval_every", "init_weights")   # a local path: differs per session   # may change on resume; everything else must match
    strip = lambda c: {**c, "train": {k: v for k, v in c["train"].items() if k not in cosmetic}}  # noqa: E731
    if cfg_path.exists() and strip(json.loads(cfg_path.read_text())) != strip(cfg):
        raise ValueError("run_dir has a different config")
    cfg_path.write_text(json.dumps(cfg, indent=1))

    torch.manual_seed(tc.seed)
    den, sb = DreamDenoiser(dcfg).to(device), Scoreboard(min(dcfg.context, 4), dcfg.num_actions).to(device)
    opt = torch.optim.AdamW(den.parameters(), lr=tc.lr, weight_decay=1e-2, eps=1e-8)
    opt_sb = torch.optim.AdamW(sb.parameters(), lr=tc.sb_lr, weight_decay=1e-4)
    sched = lambda s: min(1.0, (s + 1) / tc.warmup) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(s, tc.steps) / tc.steps)))  # noqa: E731
    dtype = _amp_dtype(tc.amp)
    scaler = torch.amp.GradScaler(enabled=dtype == torch.float16)
    step = 0
    ck = run_dir / "checkpoint.pt"
    if ck.exists():
        st = torch.load(ck, map_location=device)
        den.load_state_dict(st["den"]); sb.load_state_dict(st["sb"])
        opt.load_state_dict(st["opt"]); opt_sb.load_state_dict(st["opt_sb"]); step = st["step"]
        log(f"resumed at step {step}")
    elif tc.init_weights:
        st = torch.load(tc.init_weights, map_location=device)
        load_compatible(den, st["den"], log=log); load_scoreboard(sb, st["sb"], log=log)
        log(f"starting from weights {tc.init_weights} (their step {st.get('step')})")
    if (dcfg.memory or tc.prefix) and not (Path(cache_dir) / "pos.npy").exists():
        raise ValueError("the map memory needs a cache with positions (pos.npy): rebuild it")
    sampler = ClipSampler(cache_dir, length=tc.prefix + dcfg.context + tc.ar_steps, batch=tc.batch, seed=tc.seed + step,
                          event_frac=tc.event_frac, context=dcfg.context)
    if tc.event_frac > 0:
        log(f"event clips by action: {sampler.event_counts} | {tc.event_frac:.0%} of each batch")
    n_den, n_sb = sum(p.numel() for p in den.parameters()), sum(p.numel() for p in sb.parameters())
    log(f"dream: denoiser {n_den / 1e6:.2f}M + scoreboard {n_sb / 1e6:.2f}M params | {len(sampler.starts)} episodes in cache "
        f"| amp {dtype} | steps {step}/{tc.steps}")

    def save():
        tmp = run_dir / "checkpoint.tmp"
        torch.save({"den": den.state_dict(), "sb": sb.state_dict(), "opt": opt.state_dict(),
                    "opt_sb": opt_sb.state_dict(), "step": step}, tmp)
        tmp.rename(ck)
        torch.save({"den": den.state_dict(), "sb": sb.state_dict(), "step": step, "config": cfg}, run_dir / f"weights_{step}.pt")
        for old in sorted(run_dir.glob("weights_*.pt"), key=lambda p: int(p.stem.split("_")[1]))[:-2]:
            old.unlink()
        if on_save:
            on_save([ck, run_dir / f"weights_{step}.pt", cfg_path, run_dir / "metrics.jsonl", run_dir / "train.log"])
        log(f"saved checkpoint at step {step}")

    last_save, t0, acc = time.time(), time.time(), {}
    while step < tc.steps:
        for g in opt.param_groups:
            g["lr"] = tc.lr * sched(step)
        b = sampler.next()
        frames, actions, states, rewards, dones = batch_to_torch(b, device)
        pos, P = positions_to_torch(b, device), tc.prefix
        opt.zero_grad(set_to_none=True); opt_sb.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=dtype, enabled=dtype is not None):
            # backward after each dream step: same gradients, one step's activations in memory at a time
            loss, logs = den.loss(frames, actions, states, backward=lambda l: scaler.scale(l).backward(),
                                  positions=pos, prefix=P)
            sb_loss, sb_logs = sb.loss(frames[:, P:], actions[:, P:], states[:, P:], rewards[:, P:], dones[:, P:],
                                       positions=None if pos is None else pos[:, P:])
        scaler.scale(sb_loss).backward()
        scaler.unscale_(opt); scaler.unscale_(opt_sb)
        torch.nn.utils.clip_grad_norm_(den.parameters(), 1.0)
        torch.nn.utils.clip_grad_norm_(sb.parameters(), 1.0)
        scaler.step(opt); scaler.step(opt_sb); scaler.update()
        step += 1
        for k, v in {**logs, **sb_logs}.items():
            acc.setdefault(k, []).append(v)
        if step % tc.log_every == 0 or step == tc.steps:
            rec = {"step": step, **{k: float(np.mean(v)) for k, v in acc.items()},
                   "steps_per_s": tc.log_every / max(time.time() - t0, 1e-6), "lr": tc.lr * sched(step), "wall": time.time()}
            acc, t0 = {}, time.time()
            with open(run_dir / "metrics.jsonl", "a") as f:
                f.write(json.dumps(rec) + "\n")
            mv = f", move {rec['move_acc']:.3f}" if "move_acc" in rec else ""
            log(f"step {step}/{tc.steps} | denoise {rec['loss_denoise']:.4f} | scoreboard {rec['loss_scoreboard']:.4f} "
                f"(exact {rec['scoreboard_exact']:.3f}{mv}) | {rec['steps_per_s']:.2f} steps/s")
        if time.time() - last_save > tc.ckpt_every_s or step == tc.steps:
            save(); last_save = time.time()
        if eval_fn and (step % tc.eval_every == 0 or step == tc.steps):
            res = eval_fn(den, sb, step)
            (run_dir / f"eval_{step}.json").write_text(json.dumps(res, indent=1, default=float))
            if on_save:
                on_save([run_dir / f"eval_{step}.json"])
            den.train(); sb.train()
    return den, sb
