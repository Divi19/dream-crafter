"""Evaluate a Step 7 agent (a pixel policy in PyTorch) in the real Craftax-Classic game.

The game runs batched on the GPU in JAX; every step renders the 63x63 frame the agent sees (the same renderer as the
dataset and the dream), the PyTorch policy picks actions from the last 2 frames, and the game steps. Episodes run to
the end (death) or the 10,000-step limit. Worlds are the held-out evaluation worlds (dreamcrafter.env.seeds), never
used to train the dream or the agents.

    res = evaluate_real(policy, n_episodes=256, seed=0)
    res["score"], res["success_rates"]["place_table"], ...
"""

from __future__ import annotations

import time
from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np
import torch

from dreamcrafter.agents.policy import to_obs
from dreamcrafter.data.replay import get_env, get_renderer, prepare, reset, step_key
from dreamcrafter.env.seeds import eval_world_keys
from dreamcrafter.expert.evaluate import achievement_names, crafter_score


@lru_cache(maxsize=None)
def _fns():
    prepare()
    env, params = get_env()
    render = get_renderer()

    @jax.jit
    def reset_batch(world_keys, episode_keys):
        s = jax.vmap(lambda w, e: reset(w, e, 0))(world_keys, episode_keys)
        return s, jax.vmap(render)(s)

    @jax.jit
    def step_batch(states, actions, episode_keys, t):
        def one(s, a, ek):
            _, ns, r, d, _ = env.step(step_key(ek, t), s, a, params)
            return ns, r, d, render(ns), ns.achievements
        return jax.vmap(one)(states, actions, episode_keys)

    return reset_batch, step_batch


def evaluate_real(policy: torch.nn.Module, n_episodes: int = 256, seed: int = 0, greedy: bool = False,
                  max_steps: int = 10_000, offset: int = 0, log=None) -> dict:
    """Play n_episodes on held-out worlds offset..offset+n_episodes-1; per-achievement success rates (%), the Crafter
    score, mean return and length. seed changes the in-episode randomness and the policy's sampling."""
    t0 = time.time()
    reset_batch, step_batch = _fns()
    dev = next(policy.parameters()).device
    wk = jnp.asarray(eval_world_keys(offset + n_episodes)[offset:])
    ek = jax.vmap(lambda k: jax.random.fold_in(k, 1000 + seed))(wk)
    states, frame = reset_batch(wk, ek)
    cur = torch.as_tensor(np.asarray(frame), device=dev)
    prev = cur.clone()
    n_ach = len(achievement_names())
    finished = np.zeros(n_episodes, bool)
    ret, length = np.zeros(n_episodes), np.zeros(n_episodes, np.int64)
    ach = np.zeros((n_episodes, n_ach), bool)
    g = torch.Generator(device=dev).manual_seed(seed)
    policy.eval()
    for t in range(max_steps):
        obs = to_obs(torch.stack([prev, cur], 1))
        with torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
            a = policy.act(obs, greedy=greedy, generator=g)
        states, r, d, frame, achv = step_batch(states, jnp.asarray(a.cpu().numpy(), jnp.int32), ek, t)
        r, d, achv = np.asarray(r), np.asarray(d), np.asarray(achv)
        alive = ~finished
        ret += r * alive
        length += alive
        ach = np.where(alive[:, None], achv, ach)
        finished |= d
        prev, cur = cur, torch.as_tensor(np.asarray(frame), device=dev)
        if log and t % 1000 == 999:
            log(f"real game: step {t + 1}, {finished.sum()}/{n_episodes} finished")
        if finished.all():
            break
    rates = 100.0 * ach.mean(0)
    names = achievement_names()
    return {"n_episodes": n_episodes, "seed": seed, "greedy": greedy, "score": crafter_score(rates),
            "success_rates": {n: float(x) for n, x in zip(names, rates)},
            "return_mean": float(ret.mean()), "length_mean": float(length.mean()),
            "all_finished": bool(finished.all()), "seconds": round(time.time() - t0, 1)}
