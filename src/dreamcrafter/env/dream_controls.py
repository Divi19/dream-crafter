"""Dream controls: extra action IDs implemented as edits to the real Craftax-Classic state.

The world model learns these from recorded data, then the browser exposes them as buttons.
A control edits the state and then the game advances one tick with NOOP, so the recorded
"next frame" shows the effect of the edit plus one normal step of the world.

    17 MAKE_NIGHT    jump the clock forward to deep night (light ~0). The 10,000-step episode
                     limit counts timesteps, so an episode loses up to ~300 steps per use.
                     Already deep night: unchanged.
    18 SPAWN_ZOMBIE  a zombie on a free grass/path tile in view (not adjacent to the player),
                     if a zombie slot is free (max 3); otherwise nothing happens.
    19 DROP_DIAMOND  a diamond block on the tile the player faces if it is grass/sand/path,
                     else on the first such free neighbour; otherwise nothing happens.

Agents never use these (their action space is the 17 real actions).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

NUM_REAL_ACTIONS = 17
MAKE_NIGHT, SPAWN_ZOMBIE, DROP_DIAMOND = 17, 18, 19
NUM_ACTIONS = 20
CONTROL_NAMES = {MAKE_NIGHT: "make_night", SPAWN_ZOMBIE: "spawn_zombie", DROP_DIAMOND: "drop_diamond"}

NIGHT_PHASE = 0.7  # darkest point of Craftax's day cycle: light = 1 - |cos(pi * (phase + 0.3))|^3


def make_night(state, key, params):
    day = params.day_length
    phase = (state.timestep % day) / day
    already_night = jnp.abs(phase - NIGHT_PHASE) < 0.1
    shift = jnp.round(((NIGHT_PHASE - phase) % 1.0) * day).astype(jnp.int32)
    return state.replace(timestep=jnp.where(already_night, state.timestep, state.timestep + shift))


def spawn_zombie(state, key, params):
    from craftax.craftax_classic.constants import OBS_DIM, BlockType

    h, w = state.map.shape
    rows, cols = jnp.meshgrid(jnp.arange(h), jnp.arange(w), indexing="ij")
    dr, dc = jnp.abs(rows - state.player_position[0]), jnp.abs(cols - state.player_position[1])
    in_view = (dr <= OBS_DIM[0] // 2) & (dc <= OBS_DIM[1] // 2)
    not_adjacent = (dr + dc) >= 2
    walkable = (state.map == BlockType.GRASS.value) | (state.map == BlockType.PATH.value)
    ok = in_view & not_adjacent & walkable & ~state.mob_map
    free_slot = state.zombies.mask.sum() < state.zombies.mask.shape[0]
    can = free_slot & (ok.sum() > 0)

    flat = jax.random.choice(key, h * w, p=ok.reshape(-1) / jnp.maximum(ok.sum(), 1))
    pos = jnp.array([flat // w, flat % w], dtype=jnp.int32)
    i = jnp.argmax(~state.zombies.mask)
    z = state.zombies
    zombies = z.replace(
        position=z.position.at[i].set(jnp.where(can, pos, z.position[i])),
        health=z.health.at[i].set(jnp.where(can, params.zombie_health, z.health[i])),
        mask=z.mask.at[i].set(jnp.where(can, True, z.mask[i])),
        attack_cooldown=z.attack_cooldown.at[i].set(jnp.where(can, 0, z.attack_cooldown[i])),
    )
    mob_map = state.mob_map.at[pos[0], pos[1]].set(jnp.where(can, True, state.mob_map[pos[0], pos[1]]))
    return state.replace(zombies=zombies, mob_map=mob_map)


def drop_diamond(state, key, params):
    from craftax.craftax_classic.constants import DIRECTIONS, BlockType

    h, w = state.map.shape
    order = jnp.array([state.player_direction, 1, 2, 3, 4])  # facing first, then left/right/up/down
    cand = state.player_position[None, :] + DIRECTIONS[order]
    inside = (cand[:, 0] >= 0) & (cand[:, 0] < h) & (cand[:, 1] >= 0) & (cand[:, 1] < w)
    cc = jnp.clip(cand, 0, jnp.array([h - 1, w - 1]))
    tile = state.map[cc[:, 0], cc[:, 1]]
    free = inside & ((tile == BlockType.GRASS.value) | (tile == BlockType.SAND.value) |
                     (tile == BlockType.PATH.value)) & ~state.mob_map[cc[:, 0], cc[:, 1]]
    can = free.any()
    p = cc[jnp.argmax(free)]
    new_map = state.map.at[p[0], p[1]].set(jnp.where(can, BlockType.DIAMOND.value, state.map[p[0], p[1]]))
    return state.replace(map=new_map)


def step_with_controls(env, key, state, action, params):
    """env.step that also understands action IDs 17-19 (single env; vmap for batches)."""
    k_edit, k_step = jax.random.split(key)
    is_control = action >= NUM_REAL_ACTIONS
    edited = jax.lax.switch(
        jnp.clip(action - NUM_REAL_ACTIONS, 0, 2),
        [make_night, spawn_zombie, drop_diamond],
        state, k_edit, params,
    )
    state = jax.tree.map(lambda e, s: jnp.where(is_control, e, s), edited, state)
    real_action = jnp.where(is_control, 0, action)
    return env.step(k_step, state, real_action, params)
