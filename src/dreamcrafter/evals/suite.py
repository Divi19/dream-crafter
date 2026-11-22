"""Score a model on the evaluation cases, using the referee to read its frames.

All comparisons are against the real game's labels for the same actions:
  out_and_back     static-terrain accuracy when the player is back where they started
                   (tiles with creatures and the player's own tile are excluded; creatures move;
                   at night only tiles within 2 of the player, the rest is renderer noise)
  long_dream       at horizons 10/100/1000: static-terrain accuracy, inventory exact-match, vitals,
                   referee confidence (plausibility)
  action_response  per action: share of one-step predictions whose inventory, vitals, facing and
                   static terrain all match the real next frame
  inventory        inventory exact-match over all long-dream frames
  made_up_items    diamonds that appear in the dream (on screen or in the inventory) but not in the
                   real game, per 1,000 dream frames
"""

from __future__ import annotations

import numpy as np
import torch

DIAMOND_BLOCK, DIAMOND_INV, IRON_INV = 10, 4, 3
CENTER = (3, 4)


def read_frames(referee, frames: np.ndarray, device: str, batch: int = 2048) -> dict:
    """Referee readout of frames [..., 63, 63, 3] -> numpy dict with the same leading dims."""
    lead = frames.shape[:-3]
    flat = frames.reshape(-1, 63, 63, 3)
    outs = []
    for i in range(0, len(flat), batch):
        r = referee.read(torch.as_tensor(flat[i:i + batch], device=device))
        outs.append({k: v.cpu().numpy() for k, v in r.items()})
    out = {k: np.concatenate([o[k] for o in outs]) for k in outs[0]}
    return {k: v.reshape(*lead, *v.shape[1:]) for k, v in out.items()}


_ROWS, _COLS = np.meshgrid(np.arange(7), np.arange(9), indexing="ij")
RING = np.maximum(np.abs(_ROWS - CENTER[0]), np.abs(_COLS - CENTER[1]))
NIGHT_READABLE_RING = 2   # at night the renderer's noise makes outer tiles unreadable (see the Step 3 report)


def static_mask(real_mobs: np.ndarray, light: np.ndarray | None = None) -> np.ndarray:
    """Tiles to compare: no creature on them, not the player's own tile, and readable (at night,
    light < 0.5, only tiles within NIGHT_READABLE_RING of the player)."""
    m = real_mobs == 0
    m[..., CENTER[0], CENTER[1]] = False
    if light is not None:
        night = np.asarray(light) < 0.5
        m &= ~(night[..., None, None] & (RING > NIGHT_READABLE_RING))
    return m


def _rollout(model, case):
    K = case["context"]
    ctx = case["real"]["frame"][:, :K]
    return model.rollout(ctx, case["actions"], case)


def score_out_and_back(model, referee, case, device) -> dict:
    K = case["context"]
    dream = _rollout(model, case)                                   # f_K ...
    idx = case["return_index"]
    b = np.arange(len(idx))
    d_frames = dream[b, idx - K]
    r = read_frames(referee, d_frames, device)
    real_map = case["real"]["local_map"][b, idx]
    m = static_mask(case["real"]["local_mobs"][b, idx], case["real"]["light"][b, idx])
    per_case = ((r["block"] == real_map) & m).sum((1, 2)) / m.sum((1, 2))
    dist = np.array([x["distance"] for x in case["meta"]])
    return {"static_tile_acc": float(per_case.mean()),
            "static_tile_acc_by_distance": {int(n): float(per_case[dist == n].mean()) for n in np.unique(dist)},
            "perfect_return_frac": float((per_case == 1).mean())}


def score_episodes(model, referee, case, device, horizons=(10, 100, 1000)) -> dict:
    K = case["context"]
    dream = _rollout(model, case)
    T = dream.shape[1]
    real = case["real"]
    valid = real["valid"][:, K:K + T]
    r = read_frames(referee, dream, device)
    rl_map, rl_mobs = real["local_map"][:, K:K + T], real["local_mobs"][:, K:K + T]
    rl_inv, rl_vit = real["inventory"][:, K:K + T].clip(0, 9), real["vitals"][:, K:K + T].clip(0, 9)
    m = static_mask(rl_mobs, real["light"][:, K:K + T]) & valid[..., None, None]
    tile_ok = ((r["block"] == rl_map) & m).sum((2, 3)) / np.maximum(m.sum((2, 3)), 1)
    inv_ok = (r["inventory"] == rl_inv).all(-1)
    vit_ok = (r["vitals"] == rl_vit).all(-1)
    conf = r["block_conf"].mean((2, 3))
    res = {"horizon": {}}
    for h in horizons:
        if h > T:
            continue
        t = h - 1
        v = valid[:, t]
        if v.sum() == 0:
            continue
        acc = tile_ok[v, t]
        res["horizon"][h] = {"n": int(v.sum()), "static_tile_acc": float(acc.mean()),
                             # standard error over episodes: how much the score moves from case sampling alone
                             "static_tile_acc_se": float(acc.std(ddof=1) / np.sqrt(len(acc))) if len(acc) > 1 else 0.0,
                             "inventory_exact": float(inv_ok[v, t].mean()), "vitals_exact": float(vit_ok[v, t].mean()),
                             "referee_confidence": float(conf[v, t].mean())}
    res["inventory_exact_all_frames"] = float(inv_ok[valid].mean())
    # made-up diamonds: on screen where the real game has none in view, or in the inventory beyond the real count
    real_has_d = (rl_map == DIAMOND_BLOCK).any((2, 3))
    fake_tile = (r["block"] == DIAMOND_BLOCK).any((2, 3)) & ~real_has_d & valid
    fake_inv = (r["inventory"][..., DIAMOND_INV] > rl_inv[..., DIAMOND_INV]) & valid
    frames = int(valid.sum())
    res["made_up_diamond_tiles_per_1k"] = 1000 * float(fake_tile.sum()) / max(frames, 1)
    res["made_up_diamond_inventory_per_1k"] = 1000 * float(fake_inv.sum()) / max(frames, 1)
    res["frames"] = frames
    return res


def score_actions(model, referee, case, device) -> dict:
    K = case["context"]
    dream = _rollout(model, case)[:, 0]
    real = case["real"]
    r = read_frames(referee, dream, device)
    m = static_mask(real["local_mobs"][:, K], real["light"][:, K])
    tiles = ((r["block"] == real["local_map"][:, K]) | ~m).all((1, 2))
    asleep = real["sleeping"][:, K].astype(bool)   # the sleeping sprite does not show facing
    ok = (tiles & (r["inventory"] == real["inventory"][:, K].clip(0, 9)).all(-1)
          & (r["vitals"] == real["vitals"][:, K].clip(0, 9)).all(-1)
          & ((r["direction"] == real["direction"][:, K]) | asleep))
    acts = case["action"]
    per = {int(a): float(ok[acts == a].mean()) for a in np.unique(acts)}
    return {"all_correct": float(ok.mean()), "per_action": per}


def run_suite(model, referee, cases: dict, device: str = "cuda") -> dict:
    out = {"model": getattr(model, "name", type(model).__name__)}
    if "out_and_back" in cases:
        out["out_and_back"] = score_out_and_back(model, referee, cases["out_and_back"], device)
    if "episodes" in cases:
        out["long_dream"] = score_episodes(model, referee, cases["episodes"], device)
    if "actions" in cases:
        out["action_response"] = score_actions(model, referee, cases["actions"], device)
    return out
