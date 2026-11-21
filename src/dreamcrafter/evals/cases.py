"""Test cases for the dream evaluations, all played in the REAL game on held-out evaluation worlds.

Convention (shared with every model under test): an episode is f_0, a_0, f_1, a_1, ... with
f_{t+1} = game(f_t, a_t). A case gives the model K context frames f_s .. f_{s+K-1} and the actions
a_s .. a_{s+K-2} between them, then the future actions a_{s+K-1} .. a_{s+K-2+T}; the model must
produce f_{s+K} .. f_{s+K-1+T}. The real frames and labels for all of that come from the window
renderer, so every case carries its own ground truth.

    out_and_back_cases(...)   scripted walks: N steps one way, N back (static terrain must persist)
    episode_cases(...)        windows of recorded evaluation-world episodes (long dreams, inventory)
    action_cases(...)         one-step cases grouped by action (does every key do the right thing?)
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from dreamcrafter.data.frames import BUCKETS, make_window_renderer
from dreamcrafter.env.seeds import EVAL_BASE_SEED, eval_world_keys

LEFT, RIGHT, UP, DOWN = 1, 2, 3, 4
OPPOSITE = {LEFT: RIGHT, RIGHT: LEFT, UP: DOWN, DOWN: UP}


def render_cases(world_keys, episode_keys, scenarios, actions, starts, window) -> dict:
    """Real frames + labels for windows [start, start + window] (numpy, [B, window + 1, ...])."""
    need = int(np.max(starts)) + window
    max_start = next((b for b in BUCKETS if b >= need), need) - window
    acts = np.zeros((len(starts), max_start + window), np.int32)
    acts[:, :actions.shape[1]] = actions[:, :max_start + window]
    fn = make_window_renderer(window, max_start)
    out = fn(jnp.asarray(world_keys), jnp.asarray(episode_keys), jnp.asarray(scenarios, jnp.int32),
             jnp.asarray(acts), jnp.asarray(starts, jnp.int32))
    return jax.device_get(out)


def out_and_back_cases(context: int, distances=(2, 4, 8, 12), worlds_per: int = 8, offset: int = 0) -> dict:
    """For each direction x distance x world: K context frames (standing still), N moves out, N back.
    `return_index[i]` is the frame index (within the case window) at which the player is back."""
    dirs = [LEFT, RIGHT, UP, DOWN]
    n_cases = len(dirs) * len(distances) * worlds_per
    wkeys = np.asarray(eval_world_keys(offset + n_cases))[offset:]
    ekeys = np.asarray(jax.random.split(jax.random.fold_in(jax.random.PRNGKey(EVAL_BASE_SEED + 7), offset), n_cases))
    L = context - 1 + 2 * max(distances)
    actions = np.zeros((n_cases, L), np.int32)
    ret, meta = np.zeros(n_cases, np.int64), []
    i = 0
    for d in dirs:
        for n in distances:
            for _ in range(worlds_per):
                a = [0] * (context - 1) + [d] * n + [OPPOSITE[d]] * n
                actions[i, :len(a)] = a
                ret[i] = len(a)            # frame index after the last action
                meta.append({"direction": d, "distance": n})
                i += 1
    real = render_cases(wkeys, ekeys, np.zeros(n_cases, np.int32), actions, np.zeros(n_cases, np.int64), L)
    return {"kind": "out_and_back", "context": context, "actions": actions, "real": real, "return_index": ret,
            "meta": meta, "world_keys": wkeys, "episode_keys": ekeys}


def episode_cases(shard: dict, context: int, horizon: int, n: int, seed: int = 0) -> dict:
    """Windows of recorded evaluation-world episodes: K context frames then `horizon` dream steps.
    Prefers episodes long enough for the full horizon; shorter ones are padded (see real['valid'])."""
    rng = np.random.default_rng(seed)
    L = shard["length"].astype(np.int64)
    need = context - 1 + horizon
    long_enough = np.nonzero(L >= need)[0]
    pool = long_enough if len(long_enough) >= n else np.argsort(-L)[:max(n, 1)]
    idx = rng.choice(pool, size=min(n, len(pool)), replace=False)
    starts = np.array([rng.integers(0, max(L[i] - need, 0) + 1) for i in idx])
    acts = np.zeros((len(idx), int(starts.max()) + need), np.int32)
    for j, i in enumerate(idx):
        a = shard["actions_flat"][shard["offsets"][i]:shard["offsets"][i + 1]]
        acts[j, :min(len(a), acts.shape[1])] = a[:acts.shape[1]]
    real = render_cases(shard["world_keys"][idx], shard["episode_keys"][idx], shard["scenario"][idx], acts, starts, need)
    real["valid"] = (starts[:, None] + np.arange(need + 1)[None]) <= L[idx][:, None]
    win_actions = np.stack([acts[j, s:s + need] for j, s in enumerate(starts)])
    return {"kind": "episode", "context": context, "horizon": horizon, "actions": win_actions, "real": real,
            "episode_index": idx, "start": starts, "full_horizon": bool(len(long_enough) >= n)}


def action_cases(shard: dict, context: int, per_action: int = 16, n_actions: int = 20, seed: int = 0) -> dict:
    """One-step cases: for each action id, `per_action` (episode, t) pairs where that action was taken
    at step t >= context - 1; the model sees f_{t-K+1} .. f_t and must produce f_{t+1}."""
    rng = np.random.default_rng(seed)
    pairs = {a: [] for a in range(n_actions)}
    for i in rng.permutation(len(shard["length"])):
        a = shard["actions_flat"][shard["offsets"][i]:shard["offsets"][i + 1]]
        for t in rng.permutation(np.arange(context - 1, len(a)))[:64]:
            if len(pairs[int(a[t])]) < per_action:
                pairs[int(a[t])].append((int(i), int(t)))
        if all(len(v) >= per_action for v in pairs.values()):
            break
    items = [(act, i, t) for act, v in pairs.items() for (i, t) in v]
    idx = np.array([i for _, i, _ in items]); ts = np.array([t for _, _, t in items])
    starts = ts - (context - 1)
    acts = np.zeros((len(items), int(ts.max()) + 1), np.int32)
    for j, i in enumerate(idx):
        a = shard["actions_flat"][shard["offsets"][i]:shard["offsets"][i + 1]]
        acts[j, :min(len(a), acts.shape[1])] = a[:acts.shape[1]]
    real = render_cases(shard["world_keys"][idx], shard["episode_keys"][idx], shard["scenario"][idx], acts, starts, context)
    win_actions = np.stack([acts[j, s:s + context] for j, s in enumerate(starts)])
    return {"kind": "action", "context": context, "actions": win_actions, "real": real,
            "action": np.array([a for a, _, _ in items]), "count_per_action": {a: len(v) for a, v in pairs.items()}}
