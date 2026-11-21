"""Data-collection policies, mixed per episode inside one batched rollout.

    EXPERT      PPO expert (symbolic obs), with probability eps a uniformly random game action
    RANDOM      uniform over the 17 game actions
    HUMANLIKE   sticky and idle-heavy: keeps the previous action with prob `stick`, otherwise
                NOOP with prob `idle`, otherwise a random game action (humans idle and repeat keys)

On top of any policy, each step is replaced by a dream control (17-19) with prob `p_control`.
Every random choice uses keys derived from the episode key, so the recorded actions are a
deterministic function of the episode's keys (recording itself is reproducible).
"""

from __future__ import annotations

import json
from pathlib import Path

import jax
import jax.numpy as jnp

from dreamcrafter.env.dream_controls import NUM_REAL_ACTIONS

EXPERT, RANDOM, HUMANLIKE = 0, 1, 2
POLICY_NAMES = {EXPERT: "expert", RANDOM: "random", HUMANLIKE: "humanlike"}


def load_expert(policy_path: str | Path):
    """Loads policy_<update>.msgpack (+ .json config) saved by the PPO trainer.
    Returns (apply_fn, params) where apply_fn(params, obs) -> (distribution, value)."""
    from flax import serialization

    from dreamcrafter.expert.networks import ActorCritic
    from dreamcrafter.expert.ppo import PPOConfig

    policy_path = Path(policy_path)
    meta = json.loads(policy_path.with_suffix(".json").read_text())
    cfg = PPOConfig(**meta["config"])
    net = ActorCritic(NUM_REAL_ACTIONS, cfg.layer_size, cfg.activation)
    template = net.init(jax.random.PRNGKey(0), jnp.zeros((1, 1345)))
    params = serialization.from_bytes(template, policy_path.read_bytes())
    return net.apply, params


def choose_action(key, obs, prev_action, policy_type, eps, stick, idle, p_control, expert_apply, expert_params):
    """Single env (vmap over episodes). policy_type/eps/stick/idle/p_control are per-episode scalars."""
    k_exp, k_eps, k_epsa, k_stick, k_idle, k_rand, k_ctrl, k_ctrla = jax.random.split(key, 8)
    rand_a = jax.random.randint(k_rand, (), 0, NUM_REAL_ACTIONS)

    if expert_apply is not None:
        pi, _ = expert_apply(expert_params, obs[None])
        exp_a = pi.sample(seed=k_exp)[0]
    else:
        exp_a = rand_a
    exp_a = jnp.where(jax.random.uniform(k_eps) < eps, jax.random.randint(k_epsa, (), 0, NUM_REAL_ACTIONS), exp_a)

    prev_real = jnp.where(prev_action < NUM_REAL_ACTIONS, prev_action, 0)
    human_a = jnp.where(jax.random.uniform(k_stick) < stick, prev_real,
                        jnp.where(jax.random.uniform(k_idle) < idle, 0, rand_a))

    a = jnp.select([policy_type == EXPERT, policy_type == RANDOM], [exp_a, rand_a], human_a)
    ctrl = NUM_REAL_ACTIONS + jax.random.randint(k_ctrla, (), 0, 3)
    return jnp.where(jax.random.uniform(k_ctrl) < p_control, ctrl, a).astype(jnp.int32)
