"""Windowed frames match full replays: game labels exactly, pixels within +-1 (night rounding).

    PYTHONPATH=src python tests/test_frames.py <shard.npz>
"""
import sys

import jax
import jax.numpy as jnp
import numpy as np

from dreamcrafter.data.dataset import episode, load_shard
from dreamcrafter.data.frames import WindowSampler
from dreamcrafter.data.replay import replay_jit

LABELS = ["local_map", "local_mobs", "position", "direction", "inventory", "vitals", "sleeping", "light",
          "achievements", "timestep"]

sh = load_shard(sys.argv[1])
b = jax.device_get(WindowSampler([sh], window=8, batch=16, seed=1).next())
worst = 0
for j in range(16):
    i, s = int(b["episode_index"][j]), int(b["start"][j])
    e = episode(sh, i)
    full = jax.device_get(replay_jit(e["world_keys"], e["episode_keys"], jnp.asarray(e["actions"], jnp.int32), int(e["scenario"])))
    n = min(9, int(e["length"]) - s + 1)
    bad = [k for k in LABELS if not np.array_equal(b[k][j, :n], full[k][s:s + n])]
    assert not bad, f"window {j}: labels differ {bad}"
    worst = max(worst, int(np.abs(b["frame"][j, :n].astype(int) - full["frame"][s:s + n].astype(int)).max()))
assert worst <= 1, f"pixel difference {worst} > 1"
print(f"ok: 16 windows, labels exact, max pixel diff {worst}")
