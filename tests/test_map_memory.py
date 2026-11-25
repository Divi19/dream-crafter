"""The map memory lines real frames up to the pixel: after a scripted walk, the view read back from the
memory at the player's position matches the real frame on remembered tiles (up to the slow daylight
change, a few 8-bit levels per 10 steps), apart from tiles with creatures, the player's own tile and the tile
the player just left (its old sprite). A creature remembered where it no longer is may differ; a one-tile
misalignment would fail almost every tile. Also checks that
move classes and positions round-trip."""

import numpy as np
import pytest
import torch

jax = pytest.importorskip("jax")

from dreamcrafter.data.replay import replay_jit  # noqa: E402
from dreamcrafter.env.seeds import eval_world_keys  # noqa: E402
from dreamcrafter.world_model.memory import (  # noqa: E402
    CENTER_COL, CENTER_ROW, MAP_H, TILE, MapMemory, apply_move, move_class)

LEFT, RIGHT, UP, DOWN = 1, 2, 3, 4


def _walk():
    acts = [0, 0, 0] + [RIGHT] * 5 + [DOWN] * 3 + [LEFT] * 5 + [UP] * 3 + [RIGHT] * 2
    wk = eval_world_keys(4096)[-1]
    r = jax.device_get(replay_jit(wk, jax.random.fold_in(wk, 7), jax.numpy.asarray(acts, jax.numpy.int32)))
    frames = torch.as_tensor(np.array(r["frame"])).movedim(-1, -3).float() / 127.5 - 1   # [T+1, 3, 63, 63]
    return frames, torch.as_tensor(np.asarray(r["position"])), np.asarray(r["local_mobs"]), acts


def test_memory_matches_real_frames_on_remembered_tiles():
    frames, pos, mobs, _ = _walk()
    T = len(frames)
    mem = MapMemory(1, "cpu")
    checked, good = 0, 0
    for t in range(T):
        if t > 0:
            got = mem.read(pos[t:t + 1])[0]
            seen = got[3, :MAP_H] > 0
            real = frames[t, :, :MAP_H]
            # per tile: exact match wherever the whole tile was seen, except creatures / player / tile just left
            for r in range(7):
                for c in range(9):
                    ys, xs = slice(r * TILE, (r + 1) * TILE), slice(c * TILE, (c + 1) * TILE)
                    if not bool(seen[ys, xs].all()) or mobs[t, r, c] or (r, c) == (CENTER_ROW, CENTER_COL):
                        continue
                    d = (pos[t - 1] - pos[t]).numpy()
                    if (r, c) == (CENTER_ROW + d[0], CENTER_COL + d[1]):
                        continue                     # the tile the player just left still shows the player
                    err = float((got[:3, ys, xs] - real[:, ys, xs]).abs().max()) * 127.5
                    good += err <= 16
                    checked += 1
        mem.write(frames[t:t + 1], pos[t:t + 1])
    assert checked > 500 and good / checked > 0.98, (good, checked)


def test_memory_reaches_back_further_than_the_context():
    """Walking 5 right, 3 down, 5 left, 3 up returns the player; the first view comes back from memory
    though it left the screen many frames ago."""
    frames, pos, _, acts = _walk()
    back = 3 + 5 + 3 + 5 + 3                     # frame index after the return
    assert torch.equal(pos[back], pos[3])
    mem = MapMemory(1, "cpu")
    for t in range(back):
        mem.write(frames[t:t + 1], pos[t:t + 1])
    got = mem.read(pos[back:back + 1])[0]
    assert bool((got[3, :MAP_H] > 0).all())     # every pixel of the returning view is remembered


def test_move_classes_round_trip():
    _, pos, _, _ = _walk()
    cls = move_class(pos[:-1], pos[1:])
    assert torch.equal(apply_move(pos[:-1], cls), pos[1:].long())
    assert set(cls.tolist()) <= {0, 1, 2, 3, 4} and len(set(cls.tolist())) >= 4


def test_keep_mode_keeps_the_first_view_and_updates_near_the_player():
    """Walking out and back with drifted (here: inverted) frames after the 4 real context frames: in "keep" mode
    most of the returning view is still the real one (only tiles the player walked next to were updated), in
    "newest" mode almost none of it is."""
    frames, pos, _, _ = _walk()
    back = 3 + 5 + 3 + 5 + 3
    real = frames[3, :, :MAP_H]
    share = {}
    for mode in ("newest", "keep"):
        mem = MapMemory(1, "cpu", mode=mode)
        for t in range(4):
            mem.write(frames[t:t + 1], pos[t:t + 1])               # real context frames
        for t in range(4, back):
            mem.write(-frames[t:t + 1], pos[t:t + 1])              # "dreamed" frames that drifted
        got = mem.read(pos[back:back + 1])[0, :3, :MAP_H]
        share[mode] = float(((got - real).abs() < 0.05).all(0).float().mean())
    assert share["keep"] > 0.4 and share["newest"] < 0.1, share       # the loop passes close to much of the view
