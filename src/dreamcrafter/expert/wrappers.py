"""Vectorised env wrappers for PPO training.

Adapted from Craftax_Baselines (wrappers.py: LogWrapper, OptimisticResetVecEnvWrapper),
MIT License, Copyright (c) 2024 Michael Matthews.
https://github.com/MichaelTMatthews/Craftax_Baselines
"""

from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
from flax import struct


class _Wrapper:
    def __init__(self, env):
        self._env = env

    def __getattr__(self, name):
        return getattr(self._env, name)


@struct.dataclass
class LogEnvState:
    env_state: Any
    episode_returns: float
    episode_lengths: int
    returned_episode_returns: float
    returned_episode_lengths: int
    timestep: int


class LogWrapper(_Wrapper):
    """Tracks episode returns and lengths, exposed in `info`."""

    @partial(jax.jit, static_argnums=(0, 2))
    def reset(self, key, params=None):
        obs, env_state = self._env.reset(key, params)
        return obs, LogEnvState(env_state, 0.0, 0, 0.0, 0, 0)

    @partial(jax.jit, static_argnums=(0, 4))
    def step(self, key, state, action, params=None):
        obs, env_state, reward, done, info = self._env.step(key, state.env_state, action, params)
        ret = state.episode_returns + reward
        length = state.episode_lengths + 1
        state = LogEnvState(
            env_state=env_state,
            episode_returns=ret * (1 - done),
            episode_lengths=length * (1 - done),
            returned_episode_returns=state.returned_episode_returns * (1 - done) + ret * done,
            returned_episode_lengths=state.returned_episode_lengths * (1 - done) + length * done,
            timestep=state.timestep + 1,
        )
        info["returned_episode_returns"] = state.returned_episode_returns
        info["returned_episode_lengths"] = state.returned_episode_lengths
        info["returned_episode"] = done
        return obs, state, reward, done, info


class OptimisticResetVecEnvWrapper(_Wrapper):
    """Batched envs with cheap 'optimistic' resets: only num_envs/reset_ratio worlds are
    generated per step and shared among the envs that finished (wraps a NoAutoReset env)."""

    def __init__(self, env, num_envs: int, reset_ratio: int):
        super().__init__(env)
        assert num_envs % reset_ratio == 0, "reset_ratio must divide num_envs"
        self.num_envs = num_envs
        self.reset_ratio = reset_ratio
        self.num_resets = num_envs // reset_ratio
        self.reset_fn = jax.vmap(self._env.reset, in_axes=(0, None))
        self.step_fn = jax.vmap(self._env.step, in_axes=(0, 0, 0, None))

    @partial(jax.jit, static_argnums=(0, 2))
    def reset(self, rng, params=None):
        return self.reset_fn(jax.random.split(rng, self.num_envs), params)

    @partial(jax.jit, static_argnums=(0, 4))
    def step(self, rng, state, action, params=None):
        rng, k1, k2, k3 = jax.random.split(rng, 4)
        obs_st, state_st, reward, done, info = self.step_fn(jax.random.split(k1, self.num_envs), state, action, params)
        obs_re, state_re = self.reset_fn(jax.random.split(k2, self.num_resets), params)

        reset_indexes = jnp.arange(self.num_resets).repeat(self.reset_ratio)
        being_reset_random = jax.random.choice(
            k3, jnp.arange(self.num_envs), shape=(self.num_resets,), p=done, replace=False
        )
        being_reset_deterministic = jnp.argsort(done)[-self.num_resets:]
        being_reset = jax.lax.select(
            done.astype(jnp.int32).sum() < self.num_resets, being_reset_deterministic, being_reset_random
        )
        reset_indexes = reset_indexes.at[being_reset].set(jnp.arange(self.num_resets))
        obs_re = obs_re[reset_indexes]
        state_re = jax.tree.map(lambda x: x[reset_indexes], state_re)

        def pick(d, s_re, s_st, o_re, o_st):
            s = jax.tree.map(lambda x, y: jax.lax.select(d, x, y), s_re, s_st)
            return s, jax.lax.select(d, o_re, o_st)

        state, obs = jax.vmap(pick)(done, state_re, state_st, obs_re, obs_st)
        return obs, state, reward, done, info
