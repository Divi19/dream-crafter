"""Prints hashes of a fixed set of replays, to compare devices (CPU vs GPU) bit for bit.

    python tests/replay_reference.py   # run on each device and diff the output
"""
import hashlib
import sys

sys.path.insert(0, "src")
import jax  # noqa: E402
import numpy as np  # noqa: E402

from dreamcrafter.data.replay import replay_jit  # noqa: E402

print("backend", jax.default_backend())
for seed in range(4):
    wk, ek = jax.random.PRNGKey(100 + seed), jax.random.PRNGKey(200 + seed)
    acts = jax.random.randint(jax.random.PRNGKey(300 + seed), (600,), 0, 17)
    out = jax.device_get(replay_jit(wk, ek, acts))
    for k in sorted(out):
        h = hashlib.sha256(np.ascontiguousarray(out[k]).tobytes()).hexdigest()[:12]
        print(seed, k, h)
