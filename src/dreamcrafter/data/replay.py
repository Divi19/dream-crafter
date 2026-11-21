"""Exact replay of Craftax-Classic episodes from (world key, episode key, actions).

Every random event in a Craftax-Classic step comes from the key passed to `step`
(mob behaviour, spawns, and the night "static" noise in the renderer, which reads
state.state_rng). So we derive the key for step t as fold_in(episode_key, t), and an
episode is fully determined by:
    world_key   -> the generated world (reset)
    episode_key -> all in-episode randomness
    actions     -> what the player did
Frames and labels can then be regenerated on demand instead of stored.

Exactness: the game state (map, creatures, player, inventory, vitals, achievements) is
reproduced exactly on any device. Pixels are exact for the same compiled program on the same
device type; across devices (CPU vs GPU) or differently compiled programs (e.g. full replay vs
the windowed renderer in dreamcrafter.data.frames) the night shading can differ by +-1 in a few
pixels, because it is computed in float32 and rounded.
"""

from __future__ import annotations

from functools import lru_cache

import jax
import jax.numpy as jnp

ENV_NAME = "Craftax-Classic-Symbolic-v1"
FRAME_SHAPE = (63, 63, 3)


def step_key(episode_key, t):
    return jax.random.fold_in(episode_key, t)


@lru_cache(maxsize=None)
def get_env():
    from craftax.craftax_env import make_craftax_env_from_name

    env = make_craftax_env_from_name(ENV_NAME, auto_reset=False)
    return env, env.default_params


@lru_cache(maxsize=None)
def get_renderer():
    from craftax.craftax_classic.constants import BLOCK_PIXEL_SIZE_AGENT
    from craftax.craftax_classic.renderer import make_craftax_pixel_renderer

    render = make_craftax_pixel_renderer(BLOCK_PIXEL_SIZE_AGENT)
    return lambda state: jnp.clip(jnp.round(render(state)), 0, 255).astype(jnp.uint8)


MOB_CLASSES = ["none", "zombie", "cow", "skeleton", "arrow"]


def local_mobs(state):
    """[7, 9] int8 grid: which creature the renderer draws on each visible tile (0 = none),
    in the renderer's draw order (zombies, cows, skeletons, arrows; later ones win)."""
    from craftax.craftax_classic.constants import OBS_DIM

    dims = jnp.array(OBS_DIM, dtype=jnp.int32)
    grid = jnp.zeros(OBS_DIM, dtype=jnp.int8)
    for cls, mobs in [(1, state.zombies), (2, state.cows), (3, state.skeletons), (4, state.arrows)]:
        local = mobs.position - state.player_position + dims // 2
        on = mobs.mask & jnp.all((local >= 0) & (local < dims), axis=-1)
        r, c = jnp.clip(local[:, 0], 0, dims[0] - 1), jnp.clip(local[:, 1], 0, dims[1] - 1)
        # write in index order so the last on-screen mob of a type wins, like the renderer's scan
        def put(g, i):
            return jnp.where(on[i], g.at[r[i], c[i]].set(cls), g), None
        grid, _ = jax.lax.scan(put, grid, jnp.arange(local.shape[0]))
    return grid


def labels(state) -> dict:
    """Per-step ground truth read from the game state (all small integers / floats)."""
    from craftax.craftax_classic.constants import OBS_DIM, BlockType

    inv = state.inventory
    h, w = OBS_DIM
    pos = state.player_position
    # off-map tiles are drawn as OUT_OF_BOUNDS by the renderer, so label them that way
    padded = jnp.pad(state.map, max(OBS_DIM), constant_values=BlockType.OUT_OF_BOUNDS.value)
    local = jax.lax.dynamic_slice(padded, (pos[0] - h // 2 + max(OBS_DIM), pos[1] - w // 2 + max(OBS_DIM)), (h, w))
    return {
        "local_mobs": local_mobs(state),
        "inventory": jnp.stack([inv.wood, inv.stone, inv.coal, inv.iron, inv.diamond, inv.sapling,
                                inv.wood_pickaxe, inv.stone_pickaxe, inv.iron_pickaxe,
                                inv.wood_sword, inv.stone_sword, inv.iron_sword]).astype(jnp.int8),
        "vitals": jnp.stack([state.player_health, state.player_food, state.player_drink,
                             state.player_energy]).astype(jnp.int8),
        "position": pos.astype(jnp.int16),
        "direction": jnp.asarray(state.player_direction, jnp.int8),
        "sleeping": jnp.asarray(state.is_sleeping, jnp.bool_),
        "light": jnp.asarray(state.light_level, jnp.float32),
        "achievements": state.achievements.astype(jnp.bool_),
        "local_map": local.astype(jnp.int8),
        "timestep": jnp.asarray(state.timestep, jnp.int32),
    }


def reset(world_key, episode_key, scenario_id=0):
    """Generate the world and apply the episode's scenario edit (0 = none)."""
    from dreamcrafter.env.scenarios import apply_scenario, scenario_key

    env, params = get_env()
    _, state = env.reset(world_key, params)
    return apply_scenario(state, jnp.asarray(scenario_id, jnp.int32), scenario_key(episode_key), params)


def replay(world_key, episode_key, actions, scenario_id=0, render: bool = True):
    """Replays one episode. actions: int32 [T], 0-16 game actions, 17-19 dream controls. Returns dict of arrays with leading dim T+1
    (index 0 = state after reset, index t = state after action t-1), plus reward/done [T]."""
    env, params = get_env()
    rend = get_renderer()
    state0 = reset(world_key, episode_key, scenario_id)

    def observe(state):
        out = labels(state)
        if render:
            out["frame"] = rend(state)
        return out

    from dreamcrafter.env.dream_controls import step_with_controls

    def body(state, xs):
        t, a = xs
        _, state, reward, done, _ = step_with_controls(env, step_key(episode_key, t), state, a, params)
        return state, (observe(state), reward, done)

    T = actions.shape[0]
    _, (obs, reward, done) = jax.lax.scan(body, state0, (jnp.arange(T), actions))
    first = observe(state0)
    out = jax.tree.map(lambda a, b: jnp.concatenate([a[None], b]), first, obs)
    out["reward"], out["done"] = reward, done
    return out


_replay_jit = jax.jit(replay, static_argnames=("render",))


def prepare() -> None:
    """Build the env and renderer outside of jit. On a fresh machine Craftax processes and
    caches its textures on first use, which cannot happen while tracing."""
    get_env()
    get_renderer()


def replay_jit(world_key, episode_key, actions, scenario_id=0, render: bool = True):
    prepare()
    return _replay_jit(world_key, episode_key, actions, scenario_id, render=render)
