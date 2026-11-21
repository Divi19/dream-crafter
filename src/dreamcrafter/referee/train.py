"""Train and evaluate the referee on frames regenerated from dataset shards.

    from dreamcrafter.referee.train import train_referee, evaluate_referee
    model, log = train_referee(train_sampler, steps=4000, device="cuda")
    metrics = evaluate_referee(model, test_sampler, n_batches=20)
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Callable

import jax
import numpy as np
import torch

from dreamcrafter.referee.model import Referee, loss_fn

LABEL_KEYS = ["local_map", "local_mobs", "inventory", "vitals", "direction", "sleeping", "light"]


def to_torch(batch: dict, device) -> tuple[torch.Tensor, dict]:
    """Batch -> frames and labels as torch [N, ...]. Accepts FrameBuffer batches ([N, ...] numpy)
    or WindowSampler batches ([B, W+1, ...] jax, only `valid` frames kept)."""
    if "valid" not in batch:
        frames = torch.as_tensor(np.ascontiguousarray(batch["frame"]), device=device)
        return frames, {k: torch.as_tensor(np.ascontiguousarray(batch[k]), device=device) for k in LABEL_KEYS}
    b = jax.device_get({k: batch[k] for k in ["frame", "valid"] + LABEL_KEYS})
    v = np.asarray(b["valid"]).reshape(-1)
    flat = lambda a: np.asarray(a).reshape(-1, *np.asarray(a).shape[2:])[v]  # noqa: E731
    frames = torch.as_tensor(flat(b["frame"]), device=device)
    lab = {k: torch.as_tensor(flat(b[k]), device=device) for k in LABEL_KEYS}
    return frames, lab


def train_referee(sampler, steps: int = 4000, lr: float = 2e-3, device: str = "cuda", log_every: int = 100,
                  log: Callable[[str], None] = print, seed: int = 0) -> tuple[Referee, list[dict]]:
    torch.manual_seed(seed)
    model = Referee().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 200) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    history, t0 = [], time.time()
    log(f"referee: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M params, {steps} steps")
    for step in range(1, steps + 1):
        frames, lab = to_torch(sampler.next(), device)
        out = model(frames)
        loss, parts = loss_fn(out, lab)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % log_every == 0 or step == steps:
            with torch.no_grad():
                tile_acc = (out["block"].argmax(1) == lab["local_map"].long()).float().mean().item()
            rec = {"step": step, "loss": loss.item(), "tile_acc": tile_acc, "frames": len(frames),
                   "sec": round(time.time() - t0, 1), **{f"loss_{k}": v for k, v in parts.items()}}
            history.append(rec)
            log(f"step {step}/{steps} | loss {rec['loss']:.4f} | train tile acc {tile_acc:.4f} | {rec['sec']:.0f}s")
    return model, history


@torch.no_grad()
def evaluate_referee(model: Referee, sampler, n_batches: int = 20, device: str = "cuda") -> dict:
    """Accuracy on frames from `sampler` (use held-out evaluation worlds), split by day/night and
    by distance from the player (Chebyshev rings 0-4 on the 7x9 map)."""
    model.eval()
    rows, cols = np.meshgrid(np.arange(7), np.arange(9), indexing="ij")
    ring = torch.as_tensor(np.maximum(np.abs(rows - 3), np.abs(cols - 4)), device=device)
    acc = {"tiles": [0, 0], "tiles_day": [0, 0], "tiles_night": [0, 0], "tiles_awake_day": [0, 0],
           "mob_present_recall": [0, 0], "mob_false_positive": [0, 0], "inventory_slot": [0, 0],
           "inventory_slot_count_ge2": [0, 0],
           "inventory_frame_exact": [0, 0], "vitals_slot": [0, 0], "direction": [0, 0], "sleeping": [0, 0]}
    ring_day = {r: [0, 0] for r in range(5)}
    ring_night = {r: [0, 0] for r in range(5)}
    light_err, conf_wrong = [], []

    def add(key, correct, mask=None):
        if mask is not None:
            correct = correct[mask]
        acc[key][0] += int(correct.sum()); acc[key][1] += int(correct.numel())

    for _ in range(n_batches):
        frames, lab = to_torch(sampler.next(), device)
        r = model.read(frames)
        ok = r["block"] == lab["local_map"].long()
        day = lab["light"] >= 0.5          # the renderer adds night noise below 0.5
        awake = ~lab["sleeping"].bool()
        add("tiles", ok)
        add("tiles_day", ok, day[:, None, None].expand_as(ok))
        add("tiles_night", ok, (~day)[:, None, None].expand_as(ok))
        add("tiles_awake_day", ok, (day & awake)[:, None, None].expand_as(ok))
        for k in range(5):
            m = ring[None].expand_as(ok) == k
            for d, store in [(day, ring_day), (~day, ring_night)]:
                mm = m & d[:, None, None]
                store[k][0] += int(ok[mm].sum()); store[k][1] += int(mm.sum())
        mob_l = lab["local_mobs"].long()
        add("mob_present_recall", r["mob"] == mob_l, mob_l > 0)
        add("mob_false_positive", r["mob"] > 0, mob_l == 0)
        inv_ok = r["inventory"] == lab["inventory"].long().clamp(0, 9)
        add("inventory_slot", inv_ok)
        add("inventory_slot_count_ge2", inv_ok, lab["inventory"].long() >= 2)
        add("inventory_frame_exact", inv_ok.all(-1))
        add("vitals_slot", r["vitals"] == lab["vitals"].long().clamp(0, 9))
        add("direction", r["direction"] == lab["direction"].long(), awake)
        add("sleeping", r["sleeping"] == lab["sleeping"].bool())
        light_err.append((r["light"] - lab["light"].float()).abs().cpu())
        conf_wrong.append(r["block_conf"][~ok].cpu())
    res = {k: (c / n if n else None) for k, (c, n) in acc.items()}
    res["n_frames_tiles"] = acc["tiles"][1] // 63
    res["light_mae"] = float(torch.cat(light_err).mean())
    res["tile_acc_by_ring_day"] = {k: (c / n if n else None) for k, (c, n) in ring_day.items()}
    res["tile_acc_by_ring_night"] = {k: (c / n if n else None) for k, (c, n) in ring_night.items()}
    cw = torch.cat(conf_wrong)
    res["wrong_tiles_mean_confidence"] = float(cw.mean()) if len(cw) else None
    model.train()
    return res


def save_referee(model: Referee, path: str | Path, meta: dict) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)
    path.with_suffix(".json").write_text(json.dumps(meta, indent=1, default=str))
    return path


def load_referee(path: str | Path, device: str = "cpu") -> Referee:
    m = Referee()
    m.load_state_dict(torch.load(path, map_location=device))
    return m.to(device).eval()
