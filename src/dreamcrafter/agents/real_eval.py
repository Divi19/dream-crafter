"""Real-game evaluation of the PyTorch agents (copier, practicer, random) in Craftax-Classic.

Same protocol as the expert's evaluation (dreamcrafter.expert.evaluate): one episode per held-out
world key (dreamcrafter.env.seeds.eval_world_keys, never used for training or the dataset), up to the
10,000-step limit, per-achievement success rates, the Crafter score, returns and lengths. The
difference is the observation: the agents see the rendered 63x63 frames (the same renderer the
dataset was made with), not the symbolic vector.

The game runs in JAX and the policy in PyTorch; frames and actions cross via DLPack (zero copy on
the GPU). The loop stops as soon as every episode has finished.

    from dreamcrafter.agents.real_eval import evaluate_policy
    res = evaluate_policy(policy, num_episodes=256, device="cuda")      # policy=None: uniform random
"""

from __future__ import annotations

import time
from functools import lru_cache
from typing import Optional

import jax
import jax.numpy as jnp
import numpy as np
import torch

from dreamcrafter.agents.policy import FrameStack, PixelPolicy
from dreamcrafter.env.dream_controls import NUM_REAL_ACTIONS
from dreamcrafter.env.seeds import eval_world_keys
from dreamcrafter.expert.evaluate import achievement_names, crafter_score

STONE_TIER_AND_BEYOND = ["collect_stone", "place_stone", "make_stone_pickaxe", "make_stone_sword", "collect_coal",
                         "place_furnace", "collect_iron", "make_iron_pickaxe", "make_iron_sword", "collect_diamond"]


def jax_to_torch(x, device) -> torch.Tensor:
    try:
        t = torch.from_dlpack(x)
        return t if str(t.device) == str(torch.device(device)) else t.to(device)
    except Exception:                                       # e.g. mismatched backends: one host copy
        return torch.as_tensor(np.asarray(x), device=device)


def torch_to_jax(t: torch.Tensor):
    try:
        return jnp.from_dlpack(t.contiguous())
    except Exception:
        return jnp.asarray(t.cpu().numpy())


@lru_cache(maxsize=None)
def _game_fns():
    from dreamcrafter.data.replay import get_env, get_renderer, prepare

    prepare()
    env, params = get_env()
    render = get_renderer()

    @jax.jit
    def reset(world_keys):
        _, state = jax.vmap(env.reset, in_axes=(0, None))(world_keys, params)
        return state, jax.vmap(render)(state)

    @jax.jit
    def step(state, action, key, finished, ret, length):
        keys = jax.random.split(key, action.shape[0])
        _, state, reward, done, _ = jax.vmap(env.step, in_axes=(0, 0, 0, None))(keys, state, action, params)
        alive = ~finished
        return (state, jax.vmap(render)(state), finished | done, ret + reward * alive,
                length + alive.astype(jnp.int32), state.achievements)

    return reset, step, int(params.max_timesteps)


@torch.no_grad()
def evaluate_policy(policy: Optional[PixelPolicy], num_episodes: int = 256, seed: int = 0, greedy: bool = False,
                    max_steps: Optional[int] = None, device: str = "cuda", frame_stack: Optional[int] = None,
                    log_every: int = 0, log=print) -> dict:
    """policy None = uniform random over the 17 game actions (the random baseline)."""
    t0 = time.time()
    reset, step, limit = _game_fns()
    max_steps = max_steps or limit
    if policy is not None:
        policy.eval()
        frame_stack = policy.cfg.frame_stack
    stack = FrameStack(frame_stack or 1)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    key = jax.random.PRNGKey(seed)

    state, frame = reset(eval_world_keys(num_episodes))
    obs = stack.reset(jax_to_torch(frame, device))
    finished = jnp.zeros(num_episodes, bool)
    ret, length = jnp.zeros(num_episodes), jnp.zeros(num_episodes, jnp.int32)
    ach = jnp.zeros((num_episodes, len(achievement_names())), bool)
    n = 0
    for n in range(1, max_steps + 1):
        if policy is None:
            a = torch.randint(0, NUM_REAL_ACTIONS, (num_episodes,), device=device, generator=gen)
        else:
            a, _ = policy.act(obs, greedy=greedy, generator=gen)
        key, k = jax.random.split(key)
        alive_before = ~finished
        state, frame, finished, ret, length, ach_now = step(state, torch_to_jax(a.int()), k, finished, ret, length)
        ach = jnp.where(alive_before[:, None], ach_now, ach)      # freeze achievements once an episode ends
        obs = stack.push(jax_to_torch(frame, device))
        if n % 64 == 0 or n == max_steps:                         # host sync only every 64 steps
            if bool(finished.all()):
                break
            if log_every and n % log_every == 0:
                log(f"  eval step {n}: {int(finished.sum())}/{num_episodes} episodes finished")

    names = achievement_names()
    rates = 100.0 * np.asarray(ach, dtype=np.float64).mean(axis=0)
    rate = {nm: float(r) for nm, r in zip(names, rates)}
    ret_np, len_np = np.asarray(ret), np.asarray(length)
    return {
        "agent": "random" if policy is None else "policy",
        "num_episodes": num_episodes, "seed": seed, "greedy": greedy,
        "score": crafter_score(rates),
        "success_rates": rate,
        "stone_tier_plus_mean": float(np.mean([rate[k] for k in STONE_TIER_AND_BEYOND if k in rate])),
        "return_mean": float(ret_np.mean()), "return_std": float(ret_np.std()),
        "length_mean": float(len_np.mean()),
        "all_finished": bool(np.asarray(finished).all()), "steps_run": n,
        "eval_seconds": round(time.time() - t0, 1),
    }
