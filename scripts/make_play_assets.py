"""Starting frames and HUD atlas for the play page, rendered from the real game on this machine.

  python scripts/make_play_assets.py

Writes web/play/assets/start.json: a few starting contexts, each the first 4 frames of a
held-out evaluation world (reset, then 3 NOOPs), with the 3 actions and the 16 HUD numbers at the
last frame, and the player's map position at each frame (Step 6 map memory); and the HUD atlas
(hud.atlas()) so the page draws the HUD from the scoreboard numbers
exactly as dreamcrafter.world_model.hud.compose_hud does. Frames are uint8 HWC, base64.
"""
import argparse
import base64
import json
import pathlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]


def b64(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a, dtype=np.uint8).tobytes()).decode()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worlds", type=int, default=4)
    ap.add_argument("--out", default=str(ROOT / "web" / "play" / "assets" / "start.json"))
    a = ap.parse_args()

    import jax
    import jax.numpy as jnp

    from dreamcrafter.data.replay import replay_jit
    from dreamcrafter.env.seeds import eval_world_keys
    from dreamcrafter.world_model.hud import HUD_TOP, atlas, compose_hud, state_vector

    K = 4
    starts = []
    # the last of the eval keys: far from the start of the list the evaluation suite uses
    keys = eval_world_keys(4096)[-a.worlds:]
    for i, wk in enumerate(keys):
        ek = jax.random.fold_in(wk, 7)
        acts = jnp.zeros(K - 1, jnp.int32)
        r = jax.device_get(replay_jit(wk, ek, acts))
        frames = np.asarray(r["frame"])                       # [K, 63, 63, 3]
        st = state_vector(np.asarray(r["vitals"][-1]).astype(int), np.asarray(r["inventory"][-1]).astype(int))
        assert np.array_equal(compose_hud(st), frames[-1, HUD_TOP:]), "HUD atlas does not match the real HUD"
        starts.append({"name": f"eval world {4096 - a.worlds + i}", "frames": b64(frames),
                       "actions": [0] * (K - 1), "state": st.tolist(),
                       "positions": np.asarray(r["position"]).astype(int).tolist()})   # [K, 2] map (row, col), for the map memory
    base, tiles, positions = atlas()
    out = {"note": "Real Craftax-Classic frames (held-out eval worlds), uint8 [K,63,63,3] base64; "
                   "HUD atlas from dreamcrafter.world_model.hud.atlas().",
           "context": K, "hud_top": HUD_TOP, "starts": starts,
           "hud": {"base": b64(base), "tiles": b64(tiles), "positions": positions, "tile": 7}}
    p = pathlib.Path(a.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out))
    print(f"wrote {p} ({p.stat().st_size / 1e3:.0f} kB, {len(starts)} starts)")


if __name__ == "__main__":
    main()
