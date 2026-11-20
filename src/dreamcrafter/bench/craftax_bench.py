"""Throughput benchmarks for Craftax-Classic (JAX).

Measures environment steps per second with random actions, for symbolic and
pixel observations, using vmap over many envs and lax.scan over time. The
first call compiles; we time a second call only.
"""

from __future__ import annotations

import time


def env_steps_per_second(
    obs_type: str = "symbolic",
    num_envs: int = 1024,
    num_steps: int = 256,
    seed: int = 0,
) -> dict:
    import jax
    import jax.numpy as jnp
    from craftax.craftax_env import make_craftax_env_from_name

    name = {
        "symbolic": "Craftax-Classic-Symbolic-v1",
        "pixels": "Craftax-Classic-Pixels-v1",
    }[obs_type]
    env = make_craftax_env_from_name(name, auto_reset=True)
    params = env.default_params

    def rollout(key):
        key, reset_key = jax.random.split(key)
        reset_keys = jax.random.split(reset_key, num_envs)
        obs, state = jax.vmap(env.reset, in_axes=(0, None))(reset_keys, params)

        def body(carry, _):
            key, state = carry
            key, act_key, step_key = jax.random.split(key, 3)
            actions = jax.random.randint(act_key, (num_envs,), 0, env.num_actions)
            step_keys = jax.random.split(step_key, num_envs)
            obs, state, reward, done, info = jax.vmap(
                env.step, in_axes=(0, 0, 0, None)
            )(step_keys, state, actions, params)
            # Reduce obs so XLA can't drop the rendering work.
            return (key, state), jnp.mean(obs)

        (_, _), checks = jax.lax.scan(body, (key, state), None, length=num_steps)
        return checks.sum()

    rollout = jax.jit(rollout)
    key = jax.random.PRNGKey(seed)

    t0 = time.perf_counter()
    rollout(key).block_until_ready()
    compile_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    rollout(jax.random.PRNGKey(seed + 1)).block_until_ready()
    run_s = time.perf_counter() - t0

    total = num_envs * num_steps
    return {
        "obs_type": obs_type,
        "num_envs": num_envs,
        "num_steps": num_steps,
        "compile_s": round(compile_s, 2),
        "run_s": round(run_s, 3),
        "steps_per_s": round(total / run_s),
        "obs_shape": tuple(env.observation_space(params).shape),
    }
