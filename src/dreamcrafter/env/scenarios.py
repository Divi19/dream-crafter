"""Rare-event scenarios: edits applied to a freshly generated world before the episode starts.

The world model can only learn what it sees, and an expert seldom reaches caves, diamonds,
lava or fights at night. These start the player in such situations. Each scenario is a pure
function of (state, key, params), so an episode stays reproducible from
(world key, episode key, scenario id, actions); the edit key is fold_in(episode_key, SCENARIO_FOLD).

    0 none            normal start
    1 night           start at deep night
    2 cave            teleport onto a path/stone-area tile (dark tunnels, coal, iron nearby)
    3 near_diamond    teleport next to a diamond (with an iron pickaxe so it can be mined)
    4 near_lava       teleport near lava
    5 stone_tools     start with wood + stone pickaxe/sword and some stone, coal, wood
    6 iron_tools      start with iron pickaxe and sword plus materials
    7 zombie_fight    night, plus two zombies spawned in view
If a scenario's target tile type does not exist in the world, the player stays at the
default spawn (the edit becomes a no-op).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from dreamcrafter.env.dream_controls import make_night, spawn_zombie

SCENARIOS = ["none", "night", "cave", "near_diamond", "near_lava", "stone_tools", "iron_tools", "zombie_fight"]
NUM_SCENARIOS = len(SCENARIOS)


def _teleport_near(state, key, target_block: int, walkable_blocks: tuple[int, ...], max_dist: int = 1):
    """Move the player onto a walkable, mob-free tile within max_dist (Manhattan) of a target block."""
    from craftax.craftax_classic.constants import BlockType  # noqa: F401

    h, w = state.map.shape
    target = state.map == target_block
    near = jnp.zeros_like(target)
    for dr in range(-max_dist, max_dist + 1):
        for dc in range(-max_dist, max_dist + 1):
            if 0 < abs(dr) + abs(dc) <= max_dist:
                near = near | jnp.roll(target, (dr, dc), axis=(0, 1))
    walk = jnp.zeros_like(target)
    for b in walkable_blocks:
        walk = walk | (state.map == b)
    # keep a margin so rolled wrap-around never matters and the view stays in the map
    rows, cols = jnp.meshgrid(jnp.arange(h), jnp.arange(w), indexing="ij")
    margin = (rows >= 5) & (rows < h - 5) & (cols >= 5) & (cols < w - 5)
    ok = near & walk & ~state.mob_map & margin
    can = ok.sum() > 0
    flat = jax.random.choice(key, h * w, p=ok.reshape(-1) / jnp.maximum(ok.sum(), 1))
    pos = jnp.array([flat // w, flat % w], dtype=jnp.int32)
    return state.replace(player_position=jnp.where(can, pos, state.player_position))


def _give(state, **items):
    inv = state.inventory.replace(**{k: getattr(state.inventory, k) + v for k, v in items.items()})
    return state.replace(inventory=inv)


def _none(state, key, params):
    return state


def _night(state, key, params):
    return make_night(state, key, params)


def _cave(state, key, params):
    from craftax.craftax_classic.constants import BlockType

    return _teleport_near(state, key, BlockType.STONE.value, (BlockType.PATH.value,), max_dist=1)


def _near_diamond(state, key, params):
    from craftax.craftax_classic.constants import BlockType

    s = _teleport_near(state, key, BlockType.DIAMOND.value, (BlockType.PATH.value, BlockType.GRASS.value,
                                                             BlockType.SAND.value), max_dist=2)
    return _give(s, wood_pickaxe=1, stone_pickaxe=1, iron_pickaxe=1)


def _near_lava(state, key, params):
    from craftax.craftax_classic.constants import BlockType

    return _teleport_near(state, key, BlockType.LAVA.value, (BlockType.PATH.value, BlockType.GRASS.value,
                                                          BlockType.SAND.value), max_dist=2)


def _stone_tools(state, key, params):
    return _give(state, wood=5, stone=5, coal=1, wood_pickaxe=1, stone_pickaxe=1, wood_sword=1, stone_sword=1)


def _iron_tools(state, key, params):
    return _give(state, wood=5, stone=5, coal=2, iron=1, wood_pickaxe=1, stone_pickaxe=1, iron_pickaxe=1,
                 wood_sword=1, stone_sword=1, iron_sword=1)


def _zombie_fight(state, key, params):
    k1, k2, k3 = jax.random.split(key, 3)
    s = make_night(state, k1, params)
    s = spawn_zombie(s, k2, params)
    return spawn_zombie(s, k3, params)


_FNS = [_none, _night, _cave, _near_diamond, _near_lava, _stone_tools, _iron_tools, _zombie_fight]
assert len(_FNS) == NUM_SCENARIOS


def apply_scenario(state, scenario_id, key, params):
    """scenario_id may be traced. Returns the edited state with light level recomputed."""
    from craftax.craftax_classic.game_logic import calculate_light_level

    s = jax.lax.switch(jnp.clip(scenario_id, 0, NUM_SCENARIOS - 1), _FNS, state, key, params)
    return s.replace(light_level=calculate_light_level(s.timestep, params))


SCENARIO_FOLD = 2**31 - 1  # never a step index


def scenario_key(episode_key):
    return jax.random.fold_in(episode_key, SCENARIO_FOLD)
