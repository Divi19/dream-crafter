"""Step 7b checks of the dream as a training ground, on held-out evaluation worlds (eval-v0).

scoreboard_accuracy: the scoreboard's predicted reward and P(game over) against the real transitions. A dream that
misses achievement rewards or deaths cannot teach an agent, whatever the agent's algorithm.

sampler_steps: dream quality (the Step 4/6 suite: out-and-back, 10- and 100-step terrain, one-step error) and dream
speed at 1, 2 and 3 denoising steps per frame. Fewer steps = more imagined practice per unit of compute.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch


def auroc(y: np.ndarray, score: np.ndarray) -> float:
    """Area under the ROC curve (probability a positive scores above a negative; ties count half)."""
    from scipy.stats import rankdata
    y = np.asarray(y, bool)
    r = rankdata(score)
    n1, n0 = y.sum(), (~y).sum()
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


@torch.no_grad()
def scoreboard_accuracy(sb, cache_dir: str | Path, max_samples: int = 200_000, batch: int = 2048, device: str = "cuda") -> dict:
    """Every transition (frame i -> i+1) of the cache that has 3 frames before it in its episode."""
    d = Path(cache_dir)
    meta = json.loads((d / "meta.json").read_text())
    frames = np.load(d / "frames.npy", mmap_mode="r")
    state = np.load(d / "state.npy", mmap_mode="r")
    action = np.load(d / "action.npy", mmap_mode="r")
    reward = np.load(d / "reward.npy", mmap_mode="r")
    done = np.load(d / "done.npy", mmap_mode="r")
    K = sb.context
    idx, timeout = [], []
    for s, L in zip(meta["starts"], meta["lengths"]):
        t = np.arange(s + K - 1, s + L)                  # transitions with K frames of context
        idx.append(t)
        timeout.append(np.full(len(t), L >= 10_000))
    idx, timeout = np.concatenate(idx), np.concatenate(timeout)
    if len(idx) > max_samples:
        keep = np.sort(np.random.default_rng(0).choice(len(idx), max_samples, replace=False))
        idx, timeout = idx[keep], timeout[keep]
    pr, pe = [], []
    for b in range(0, len(idx), batch):
        j = idx[b:b + batch]
        win = j[:, None] + np.arange(-K + 1, 1)[None]
        obs = torch.as_tensor(np.asarray(frames[win]), device=device).permute(0, 1, 4, 2, 3).float() / 127.5 - 1
        obs = obs.reshape(len(j), 3 * K, 63, 63)
        o = sb(obs, torch.as_tensor(np.asarray(action[j]).astype(np.int64), device=device).clamp(min=0),
               torch.as_tensor(np.asarray(state[j]).astype(np.int64), device=device))
        pr.append(o["reward"].float().cpu().numpy()); pe.append(torch.sigmoid(o["end"].float()).cpu().numpy())
    pr, pe = np.concatenate(pr), np.concatenate(pe)
    r, dn = np.asarray(reward[idx]).astype(np.float32), np.asarray(done[idx])
    death = dn & ~timeout
    ach = r >= 0.5                                       # an achievement unlocked (+1); health terms are +-0.1
    out = {"transitions": int(len(idx)), "achievement_events": int(ach.sum()), "deaths": int(death.sum()),
           "reward_mae": float(np.abs(pr - r).mean()),
           "achievement_recall_at_0.5": float((pr[ach] >= 0.5).mean()) if ach.any() else None,
           "achievement_precision_at_0.5": float(ach[pr >= 0.5].mean()) if (pr >= 0.5).any() else None,
           "false_reward_rate_at_0.5": float((pr[~ach] >= 0.5).mean()),
           "mean_pred_reward_on_events": float(pr[ach].mean()) if ach.any() else None,
           "p_end_mean_on_deaths": float(pe[death].mean()) if death.any() else None,
           "p_end_mean_otherwise": float(pe[~dn].mean()),
           "death_recall_at_0.5": float((pe[death] >= 0.5).mean()) if death.any() else None,
           "death_recall_at_0.1": float((pe[death] >= 0.1).mean()) if death.any() else None,
           "false_end_rate_at_0.1": float((pe[~dn] >= 0.1).mean())}
    if death.any():                                      # AUROC of P(end) for deaths vs ordinary steps
        m = death | ~dn
        out["death_auroc"] = auroc(death[m], pe[m])
    return out


def sampler_steps(den, sb, referee, shards_eval, cache_dir, steps_list=(1, 2, 3), n_episodes: int = 32, log=print) -> dict:
    from dreamcrafter.agents.dreamenv import DreamEnv, StartSampler
    from dreamcrafter.agents.policy import Policy
    from dreamcrafter.evals.suite import run_suite
    from dreamcrafter.world_model.dream import DreamModel
    from dreamcrafter.world_model.step4 import make_cases, one_step_mae

    cases = make_cases(shards_eval, horizon=100, n_episodes=n_episodes, worlds_per=8)
    res = {}
    pol = Policy().cuda().eval()
    for s in steps_list:
        t0 = time.time()
        r = run_suite(DreamModel(den, sb, steps=s), referee, {k: cases[k] for k in ("out_and_back", "episodes")}, device="cuda")
        mae = one_step_mae(den, cases["episodes"], steps=s)
        env = DreamEnv(den, sb, StartSampler(cache_dir, den.cfg.context), 128, steps=s)
        obs = env.reset()
        for _ in range(2):
            obs, _, _ = env.step(pol.act(obs))
        torch.cuda.synchronize(); t1 = time.time()
        for _ in range(10):
            obs, _, _ = env.step(pol.act(obs))
        torch.cuda.synchronize()
        fps = 128 * 10 / (time.time() - t1)
        h = r["long_dream"]["horizon"]
        res[s] = {"one_step_mae": mae, "out_and_back": r["out_and_back"]["static_tile_acc"],
                  "out_and_back_by_distance": r["out_and_back"]["static_tile_acc_by_distance"],
                  "h10_tiles": h[10]["static_tile_acc"], "h100_tiles": h[100]["static_tile_acc"],
                  "h10_inv": h[10]["inventory_exact"], "fake_diamonds_per_1k": r["long_dream"]["made_up_diamond_tiles_per_1k"],
                  "dream_frames_per_s": fps}
        log(f"steps={s}: one-step MAE {mae:.2f} | out&back {res[s]['out_and_back']:.3f} | h10 {res[s]['h10_tiles']:.3f} | "
            f"h100 {res[s]['h100_tiles']:.3f} | {fps:.0f} frames/s | {time.time() - t0:.0f}s")
    return res
