"""The copier: behaviour cloning on the frozen dataset (Step 7, plan section 3.4).

It imitates the expert's actions from pixels: for every frame of an expert-policy episode in the frame cache (the
same 1.5M-frame cache of dataset v0 the dream was trained on), the observation is that frame and the one before it,
and the target is the action the expert took next. Steps where the recorded action is a dream control (17-19) are
skipped; agents only have the 17 game actions. 5% of the expert episodes are held out to watch for overfitting.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from dreamcrafter.agents.policy import N_ACTIONS, Policy, to_obs
from dreamcrafter.env.policies import EXPERT


class BCSampler:
    """Random (previous frame, frame, action) triples from expert episodes of a frame cache."""

    def __init__(self, cache_dir: str | Path, policy_of_episode: np.ndarray, batch: int, seed: int = 0,
                 holdout: float = 0.05, split: str = "train"):
        d = Path(cache_dir)
        meta = json.loads((d / "meta.json").read_text())
        self.frames = np.load(d / "frames.npy", mmap_mode="r")
        action = np.load(d / "action.npy", mmap_mode="r")
        rng = np.random.default_rng(1234)                          # the hold-out split is fixed across seeds
        eps = [i for i, e in enumerate(meta["episode_index"]) if policy_of_episode[e] == EXPERT]
        held = set(rng.choice(eps, size=max(1, int(len(eps) * holdout)), replace=False).tolist())
        use = [i for i in eps if (i in held) == (split == "val")]
        idx, prev = [], []
        for i in use:
            s, L = meta["starts"][i], meta["lengths"][i]
            t = np.arange(s, s + L)                                 # frames with an action after them
            idx.append(t)
            prev.append(np.maximum(t - 1, s))
        idx, prev = np.concatenate(idx), np.concatenate(prev)
        a = np.asarray(action[idx]).astype(np.int64)
        ok = (a >= 0) & (a < N_ACTIONS)
        self.idx, self.prev, self.action = idx[ok], prev[ok], a[ok]
        self.batch, self.rng = batch, np.random.default_rng(seed)
        self.episodes = len(use)

    def __len__(self):
        return len(self.idx)

    BLOCK = 16          # consecutive samples per random draw: one contiguous disk read instead of 2 x 16 random ones

    def next(self) -> dict:
        """B samples as B/BLOCK runs of consecutive training steps. Random single-frame reads from the 18 GB cache were
        the bottleneck on Colab's disk (2.4 steps/s); contiguous blocks read ~16x fewer, larger chunks."""
        n = max(1, self.batch // self.BLOCK)
        anchors = self.rng.integers(len(self.idx) - self.BLOCK, size=n)
        j = (anchors[:, None] + np.arange(self.BLOCK)[None]).ravel()[:self.batch]
        out = []
        for a in anchors:                                   # each block: one slice covering its frames and the ones before
            k = a + np.arange(self.BLOCK)
            s, e = int(self.prev[k].min()), int(self.idx[k].max()) + 1
            if e - s <= 4 * self.BLOCK:                     # inside one episode (skipped dream-control steps are few)
                chunk = np.asarray(self.frames[s:e])
                out.append(np.stack([chunk[self.prev[k] - s], chunk[self.idx[k] - s]], 1))
            else:                                           # the block crosses into another episode: read one by one
                out.append(np.stack([self.frames[self.prev[k]], self.frames[self.idx[k]]], 1))
        f = np.concatenate(out)[:self.batch]                # [B, 2, 63, 63, 3]
        return {"frames": f, "action": self.action[j]}


def train_copier(cache_dir, policy_of_episode, steps: int = 15_000, batch: int = 256, lr: float = 3e-4,
                 seed: int = 0, device: str = "cuda", log=print, val_every: int = 1000) -> tuple[Policy, dict]:
    torch.manual_seed(seed)
    tr = BCSampler(cache_dir, policy_of_episode, batch, seed=seed)
    va = BCSampler(cache_dir, policy_of_episode, 1024, seed=0, split="val")
    log(f"copier: {len(tr):,} train / {len(va):,} val expert steps ({tr.episodes} / {va.episodes} episodes)")
    pol = Policy().to(device)
    opt = torch.optim.AdamW(pol.parameters(), lr=lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 500) * 0.5 * (1 + math.cos(math.pi * s / steps)))
    scaler = torch.amp.GradScaler(enabled=device == "cuda")
    hist, t0, run_loss, run_acc = [], time.time(), 0.0, 0.0
    vb = va.next()
    v_obs, v_act = to_obs(torch.as_tensor(vb["frames"], device=device)), torch.as_tensor(vb["action"], device=device)
    for step in range(1, steps + 1):
        pol.train()
        b = tr.next()
        obs = to_obs(torch.as_tensor(b["frames"], device=device))
        act = torch.as_tensor(b["action"], device=device)
        with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
            logits, _ = pol(obs)
            loss = F.cross_entropy(logits.float(), act, label_smoothing=0.05)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(pol.parameters(), 1.0)
        scaler.step(opt); scaler.update(); sched.step()
        run_loss += loss.item(); run_acc += (logits.argmax(-1) == act).float().mean().item()
        if step % val_every == 0 or step == steps:
            pol.eval()
            with torch.no_grad(), torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
                vl, _ = pol(v_obs)
            n = val_every if step % val_every == 0 else step % val_every
            row = {"step": step, "train_loss": run_loss / n, "train_acc": run_acc / n,
                   "val_loss": float(F.cross_entropy(vl.float(), v_act)), "val_acc": float((vl.argmax(-1) == v_act).float().mean()),
                   "minutes": round((time.time() - t0) / 60, 1)}
            hist.append(row); run_loss = run_acc = 0.0
            log(f"copier step {step}/{steps} | loss {row['train_loss']:.3f} acc {row['train_acc']:.3f} | "
                f"val loss {row['val_loss']:.3f} acc {row['val_acc']:.3f} | {row['minutes']} min")
    return pol.eval(), {"history": hist, "train_steps": len(tr), "val_steps": len(va)}
