"""Regenerate frames + labels for training, straight from dataset shards, on the GPU.

An episode can only be re-created from its start, so a window [start, start + W] is made in
two phases, both with fixed shapes so XLA compiles once per (W, bucket):
  1. fast-forward: step the game (no rendering) for `start` steps,
  2. window: step W more times, rendering every frame and reading the labels.
Episodes are grouped into length buckets so short episodes don't pay for a 10,000-step scan.

    sampler = WindowSampler(shards, window=8, batch=128, seed=0)
    batch = sampler.next()   # dict of jax arrays: frames [B, W+1, 63, 63, 3] uint8, actions [B, W],
                             # labels [B, W+1, ...], valid [B, W+1] (False past the episode end)
"""

from __future__ import annotations

from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np

from dreamcrafter.data.replay import get_env, get_renderer, labels, prepare, reset, step_key
from dreamcrafter.env.dream_controls import step_with_controls

BUCKETS = (256, 1024, 4096, 10_000)


@lru_cache(maxsize=None)
def make_window_renderer(window: int, max_start: int):
    """jit(vmap(fn(world_key, episode_key, scenario, actions[max_start + window], start)))."""
    prepare()
    env, params = get_env()
    render = get_renderer()

    def one(world_key, episode_key, scenario, actions, start):
        state = reset(world_key, episode_key, scenario)

        def ff(s, t):
            ns = step_with_controls(env, step_key(episode_key, t), s, actions[t], params)[1]
            keep = t < start
            return jax.tree.map(lambda a, b: jnp.where(keep, a, b), ns, s), None

        state, _ = jax.lax.scan(ff, state, jnp.arange(max_start))

        def observe(s):
            out = labels(s)
            out["frame"] = render(s)
            return out

        def win(s, i):
            t = start + i
            a = jax.lax.dynamic_index_in_dim(actions, t, keepdims=False)
            _, ns, r, done, _ = step_with_controls(env, step_key(episode_key, t), s, a, params)
            return ns, (observe(ns), a, r, done)

        first = observe(state)
        _, (obs, acts, rew, done) = jax.lax.scan(win, state, jnp.arange(window))
        out = jax.tree.map(lambda a, b: jnp.concatenate([a[None], b]), first, obs)
        out["actions"], out["reward"], out["done"] = acts, rew, done
        return out

    return jax.jit(jax.vmap(one))


class WindowSampler:
    """Uniformly samples windows over all steps of the given shards (each step equally likely to
    start a window; episodes shorter than the window start at 0 and are padded, see `valid`)."""

    def __init__(self, shards: list[dict], window: int, batch: int, seed: int = 0):
        self.window, self.batch = window, batch
        self.rng = np.random.default_rng(seed)
        cols = ["world_keys", "episode_keys", "scenario", "length"]
        self.ep = {k: np.concatenate([s[k] for s in shards]) for k in cols}
        self.actions = [s["actions_flat"][s["offsets"][i]:s["offsets"][i + 1]] for s in shards
                        for i in range(len(s["length"]))]
        L = self.ep["length"].astype(np.int64)
        self.n_starts = np.maximum(L - window + 1, 1)
        self.p = self.n_starts / self.n_starts.sum()

    def __len__(self):
        return int(self.ep["length"].sum())

    def sample_indices(self):
        idx = self.rng.choice(len(self.p), size=self.batch, p=self.p)
        start = (self.rng.random(self.batch) * self.n_starts[idx]).astype(np.int64)
        return idx, start

    def next(self, idx=None, start=None):
        if idx is None:
            idx, start = self.sample_indices()
        need = int(start.max()) + self.window
        max_start = next(b for b in BUCKETS if b >= need) - self.window if need <= BUCKETS[-1] else need - self.window
        acts = np.zeros((len(idx), max_start + self.window), np.int32)
        for j, i in enumerate(idx):
            a = self.actions[i][:max_start + self.window]
            acts[j, :len(a)] = a
        fn = make_window_renderer(self.window, max_start)
        out = fn(jnp.asarray(self.ep["world_keys"][idx]), jnp.asarray(self.ep["episode_keys"][idx]),
                 jnp.asarray(self.ep["scenario"][idx], jnp.int32), jnp.asarray(acts), jnp.asarray(start, jnp.int32))
        t = start[:, None] + np.arange(self.window + 1)[None]
        out["valid"] = jnp.asarray(t <= self.ep["length"][idx][:, None])
        out["episode_index"], out["start"] = jnp.asarray(idx), jnp.asarray(start)
        return out
