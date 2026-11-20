"""Evaluate a Craftax-Classic policy on held-out worlds.

Plays one full episode per held-out world key (see dreamcrafter.env.seeds) with the
real game, up to the 10,000-step limit, and reports per-achievement success rates,
the Crafter score (geometric mean of the 22 success rates, with Craftax's +1% offset),
returns and episode lengths.
"""

from __future__ import annotations

import time
from typing import Optional

import jax
import jax.numpy as jnp
import numpy as np

from dreamcrafter.env.seeds import eval_world_keys

ENV_NAME = "Craftax-Classic-Symbolic-v1"


def achievement_names() -> list[str]:
    from craftax.craftax_classic.constants import Achievement

    return [a.name.lower() for a in sorted(Achievement, key=lambda a: a.value)]


def crafter_score(success_rates_pct: np.ndarray) -> float:
    """Geometric mean with +1 offset, in percent (same formula as Craftax / Crafter)."""
    return float(np.exp(np.mean(np.log(1 + success_rates_pct))) - 1)


def make_rollout(apply_fn, num_episodes: int, max_steps: Optional[int] = None, greedy: bool = False):
    """Returns jitted rollout(params, world_keys, policy_key) -> per-episode results."""
    from craftax.craftax_env import make_craftax_env_from_name

    env = make_craftax_env_from_name(ENV_NAME, auto_reset=False)
    params_env = env.default_params
    max_steps = max_steps or int(params_env.max_timesteps)
    n_ach = len(achievement_names())

    def rollout(params, world_keys, policy_key):
        obs, state = jax.vmap(env.reset, in_axes=(0, None))(world_keys, params_env)
        carry0 = dict(
            obs=obs, state=state, key=policy_key,
            finished=jnp.zeros(num_episodes, bool),
            ret=jnp.zeros(num_episodes), length=jnp.zeros(num_episodes, jnp.int32),
            ach=jnp.zeros((num_episodes, n_ach), bool),
        )

        def step(c, _):
            key, k_act, k_env = jax.random.split(c["key"], 3)
            pi, _ = apply_fn(params, c["obs"])
            action = pi.mode() if greedy else pi.sample(seed=k_act)
            obs, state, reward, done, _ = jax.vmap(env.step, in_axes=(0, 0, 0, None))(
                jax.random.split(k_env, num_episodes), c["state"], action, params_env)
            alive = ~c["finished"]
            ach = jnp.where(alive[:, None], state.achievements, c["ach"])
            return dict(
                obs=obs, state=state, key=key,
                finished=c["finished"] | done,
                ret=c["ret"] + reward * alive,
                length=c["length"] + alive.astype(jnp.int32),
                ach=ach,
            ), None

        c, _ = jax.lax.scan(step, carry0, None, max_steps)
        return {"ach": c["ach"], "ret": c["ret"], "length": c["length"], "finished": c["finished"]}

    return jax.jit(rollout)


def evaluate(network, params, num_episodes: int = 256, seed: int = 0, greedy: bool = False,
             max_steps: Optional[int] = None) -> dict:
    t0 = time.time()
    rollout = make_rollout(network.apply, num_episodes, max_steps, greedy)
    out = jax.device_get(rollout(params, eval_world_keys(num_episodes), jax.random.PRNGKey(seed)))
    names = achievement_names()
    rates = 100.0 * np.asarray(out["ach"], dtype=np.float64).mean(axis=0)
    return {
        "num_episodes": num_episodes,
        "greedy": greedy,
        "score": crafter_score(rates),
        "success_rates": {n: float(r) for n, r in zip(names, rates)},
        "return_mean": float(np.mean(out["ret"])),
        "length_mean": float(np.mean(out["length"])),
        "all_finished": bool(np.all(out["finished"])),
        "eval_seconds": round(time.time() - t0, 1),
    }
