"""The copier: behaviour cloning on dataset v0 (frames -> the action the data-collection policy took).

Reads the same on-disk frame cache as the dream (dreamcrafter.data.cache), so both agents learn
from exactly the same frozen data. Dream-control actions (17-19) are not in the agents' action
space; samples whose target is a dream control are left out of the loss.

    from dreamcrafter.agents.copier import BCConfig, train_copier
    policy = train_copier(BCConfig(run="copier_s0", seed=0), cache_dir, run_dir, eval_fn=...)

Prints one progress line per log interval, checkpoints and resumes from run_dir, like
dreamcrafter.world_model.train.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import torch
import torch.nn.functional as F

from dreamcrafter.agents.policy import PixelPolicy, PolicyConfig, save_policy
from dreamcrafter.data.cache import ClipSampler
from dreamcrafter.env.dream_controls import NUM_REAL_ACTIONS


@dataclass
class BCConfig:
    run: str = "copier"
    steps: int = 20_000
    batch: int = 256
    lr: float = 3e-4
    weight_decay: float = 1e-4
    warmup: int = 500
    label_smoothing: float = 0.0
    policy: PolicyConfig = field(default_factory=PolicyConfig)
    log_every: int = 200
    ckpt_every_s: float = 900.0
    eval_every: int = 5000
    seed: int = 0


def bc_batch(b: dict, frame_stack: int, device):
    """Clip of frame_stack + 1 frames -> obs [B, F, 63, 63, 3] uint8, target [B] long, valid [B] bool."""
    obs = torch.as_tensor(b["frames"][:, :frame_stack], device=device)
    tgt = torch.as_tensor(b["action"][:, frame_stack - 1], device=device).long()
    valid = (tgt >= 0) & (tgt < NUM_REAL_ACTIONS)
    return obs, tgt.clamp(0, NUM_REAL_ACTIONS - 1), valid


def bc_loss(policy: PixelPolicy, obs, tgt, valid, label_smoothing: float = 0.0):
    logits, _ = policy(obs)
    ce = F.cross_entropy(logits.float(), tgt, reduction="none", label_smoothing=label_smoothing)
    n = valid.sum().clamp(min=1)
    loss = (ce * valid).sum() / n
    acc = ((logits.argmax(-1) == tgt) & valid).sum() / n
    return loss, {"loss_bc": float(loss.detach()), "acc": float(acc), "valid_frac": float(valid.float().mean())}


def train_copier(cfg: BCConfig, cache_dir: str | Path, run_dir: str | Path, device: str = "cuda",
                 eval_fn: Optional[Callable] = None, on_save: Optional[Callable[[list], None]] = None,
                 log: Callable[[str], None] = print, sampler=None) -> PixelPolicy:
    """eval_fn(policy, step) -> dict (e.g. a real-game evaluation); its result is saved as eval_<step>.json.
    `sampler` overrides the cache sampler (tests); it must have .next() like ClipSampler."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    conf = {"bc": asdict(cfg)}
    cfg_path = run_dir / "config.json"
    cosmetic = ("log_every", "ckpt_every_s", "eval_every")
    strip = lambda c: {k: v for k, v in c["bc"].items() if k not in cosmetic}  # noqa: E731
    if cfg_path.exists() and strip(json.loads(cfg_path.read_text())) != strip(conf):
        raise ValueError("run_dir has a different config")
    cfg_path.write_text(json.dumps(conf, indent=1))

    torch.manual_seed(cfg.seed)
    Fs = cfg.policy.frame_stack
    policy = PixelPolicy(cfg.policy).to(device)
    opt = torch.optim.AdamW(policy.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = lambda s: min(1.0, (s + 1) / cfg.warmup) * 0.5 * (1 + math.cos(math.pi * min(s, cfg.steps) / cfg.steps))  # noqa: E731
    step, ck = 0, run_dir / "checkpoint.pt"
    if ck.exists():
        st = torch.load(ck, map_location=device)
        policy.load_state_dict(st["policy"]); opt.load_state_dict(st["opt"]); step = st["step"]
        log(f"resumed at step {step}")
    sampler = sampler or ClipSampler(cache_dir, length=Fs + 1, batch=cfg.batch, seed=cfg.seed + step)
    log(f"copier: {sum(p.numel() for p in policy.parameters()) / 1e6:.2f}M params | frame_stack {Fs} | steps {step}/{cfg.steps}")

    def save():
        tmp = run_dir / "checkpoint.tmp"
        torch.save({"policy": policy.state_dict(), "opt": opt.state_dict(), "step": step}, tmp)
        tmp.rename(ck)
        save_policy(policy, run_dir / "policy.pt", step=step, agent="copier")
        if on_save:
            on_save([ck, run_dir / "policy.pt", cfg_path, run_dir / "metrics.jsonl"])
        log(f"saved checkpoint at step {step}")

    last_save, t0, acc = time.time(), time.time(), {}
    policy.train()
    while step < cfg.steps:
        for g in opt.param_groups:
            g["lr"] = cfg.lr * sched(step)
        obs, tgt, valid = bc_batch(sampler.next(), Fs, device)
        loss, logs = bc_loss(policy, obs, tgt, valid, cfg.label_smoothing)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()
        step += 1
        for k, v in logs.items():
            acc.setdefault(k, []).append(v)
        if step % cfg.log_every == 0 or step == cfg.steps:
            rec = {"step": step, **{k: float(np.mean(v)) for k, v in acc.items()},
                   "steps_per_s": len(acc["loss_bc"]) / max(time.time() - t0, 1e-6), "wall": time.time()}
            acc, t0 = {}, time.time()
            with open(run_dir / "metrics.jsonl", "a") as f:
                f.write(json.dumps(rec) + "\n")
            log(f"step {step}/{cfg.steps} | bc {rec['loss_bc']:.4f} | acc {rec['acc']:.3f} | {rec['steps_per_s']:.1f} steps/s")
        if time.time() - last_save > cfg.ckpt_every_s or step == cfg.steps:
            save(); last_save = time.time()
        if eval_fn and (step % cfg.eval_every == 0 or step == cfg.steps):
            policy.eval()
            res = eval_fn(policy, step)
            (run_dir / f"eval_{step}.json").write_text(json.dumps(res, indent=1, default=float))
            if on_save:
                on_save([run_dir / f"eval_{step}.json"])
            policy.train()
    return policy.eval()
