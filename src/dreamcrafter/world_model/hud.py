"""The HUD (bottom two tile rows: vitals + inventory) drawn exactly from the scoreboard numbers.

Craftax draws each HUD slot as a 7x7 tile that depends only on that slot's value (icon or empty,
plus a digit), and the HUD is unaffected by day/night and sleeping. So the HUD can be composed
from an atlas of [slot, value 0-9] tiles. The world model never has to paint the HUD: it is drawn
from the predicted state vector, so it is always crisp and consistent (plan section 3.3, option 1).

State vector order (16 slots): health, food, drink, energy, then the 12 inventory items in
dreamcrafter.data.replay.labels order (wood, stone, coal, iron, diamond, sapling, wood/stone/iron
pickaxe, wood/stone/iron sword).
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

TILE, HUD_TOP, N_SLOTS, N_VALUES = 7, 49, 16, 10
INV_FIELDS = ["wood", "stone", "coal", "iron", "diamond", "sapling", "wood_pickaxe", "stone_pickaxe",
              "iron_pickaxe", "wood_sword", "stone_sword", "iron_sword"]


def _state_with(values: np.ndarray):
    """A real game state whose 16 HUD numbers are `values` (everything else from a fixed world)."""
    import jax
    import jax.numpy as jnp

    from dreamcrafter.data.replay import reset

    s = reset(jax.random.PRNGKey(0), jax.random.PRNGKey(0), 0)
    v = [jnp.asarray(int(x), jnp.int32) for x in values]
    inv = s.inventory.replace(**{f: v[4 + i] for i, f in enumerate(INV_FIELDS)})
    return s.replace(player_health=v[0], player_food=v[1], player_drink=v[2], player_energy=v[3], inventory=inv)


def _render_hud(values: np.ndarray) -> np.ndarray:
    from dreamcrafter.data.replay import get_renderer, prepare

    prepare()
    return np.asarray(get_renderer()(_state_with(values)))[HUD_TOP:]


@lru_cache(maxsize=None)
def atlas() -> tuple[np.ndarray, np.ndarray, list]:
    """Returns (base [14, 63, 3] uint8 HUD with every slot 0, tiles [16, 10, 7, 7, 3] uint8,
    positions: list of (row, col) tile position for each slot)."""
    base = _render_hud(np.zeros(N_SLOTS, int))
    positions = []
    for slot in range(N_SLOTS):
        v = np.zeros(N_SLOTS, int)
        v[slot] = 5
        diff = np.abs(_render_hud(v).astype(int) - base.astype(int)).sum(-1)
        rows, cols = np.nonzero(diff)
        if len(rows) == 0:
            raise RuntimeError(f"HUD slot {slot} not found")
        positions.append((int(rows.min()) // TILE, int(cols.min()) // TILE))
    tiles = np.zeros((N_SLOTS, N_VALUES, TILE, TILE, 3), np.uint8)
    for value in range(N_VALUES):
        hud = _render_hud(np.full(N_SLOTS, value))
        for slot, (r, c) in enumerate(positions):
            tiles[slot, value] = hud[r * TILE:(r + 1) * TILE, c * TILE:(c + 1) * TILE]
    return base, tiles, positions


def compose_hud(values: np.ndarray) -> np.ndarray:
    """values [..., 16] ints 0-9 -> HUD pixels [..., 14, 63, 3] uint8."""
    base, tiles, positions = atlas()
    values = np.clip(np.asarray(values), 0, 9)
    lead = values.shape[:-1]
    out = np.broadcast_to(base, (*lead, *base.shape)).copy()
    for slot, (r, c) in enumerate(positions):
        out[..., r * TILE:(r + 1) * TILE, c * TILE:(c + 1) * TILE, :] = tiles[slot][values[..., slot]]
    return out


def state_vector(vitals: np.ndarray, inventory: np.ndarray) -> np.ndarray:
    """[..., 4] vitals + [..., 12] inventory -> [..., 16] int, clipped to 0-9."""
    return np.clip(np.concatenate([vitals, inventory], -1), 0, 9).astype(np.int64)


def paste_hud(frames: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Overwrite the HUD rows of frames [..., 63, 63, 3] with the HUD drawn from values [..., 16]."""
    out = np.array(frames, copy=True)
    out[..., HUD_TOP:63, :, :] = compose_hud(values)
    return out
