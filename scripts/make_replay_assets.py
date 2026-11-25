"""Replay recordings for the play page's replay mode, rendered from the real game on this machine.

  python scripts/make_replay_assets.py --shard path/to/eval-v0/shards/shard_00000.npz

Picks expert episodes from a held-out evaluation shard (no scenario edits) that place a table and make a
wooden pickaxe and use no dream controls in the window, replays the first --steps steps exactly (world key, episode key, actions) and writes
web/play/assets/replays.json: per recording, all frames as one PNG strip (63 wide, 63*(T+1) tall,
base64), the T actions, and the 16 HUD numbers at frame K-1 so the dream can start from the same
K real frames and then receive the same keypresses.
"""
import argparse
import base64
import io
import json
import pathlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]


def png_strip(frames: np.ndarray) -> str:
    from PIL import Image
    T, H, W, C = frames.shape
    buf = io.BytesIO()
    Image.fromarray(frames.reshape(T * H, W, C)).save(buf, format="PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", required=True)
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--out", default=str(ROOT / "web" / "play" / "assets" / "replays.json"))
    a = ap.parse_args()

    import jax.numpy as jnp

    from dreamcrafter.data.dataset import episode, load_shard
    from dreamcrafter.data.replay import replay_jit
    from dreamcrafter.env.policies import EXPERT
    from dreamcrafter.expert.evaluate import achievement_names
    from dreamcrafter.world_model.hud import state_vector

    K = 4
    names = achievement_names()
    need = [names.index("place_table"), names.index("make_wood_pickaxe")]
    sh = load_shard(a.shard)
    ok = (sh["policy"] == EXPERT) & (sh["scenario"] == 0) & (sh["length"] >= a.steps) & sh["achievements"][:, need].all(1)
    no_controls = np.array([(episode(sh, int(i))["actions"][: a.steps] < 17).all() for i in range(len(ok))])
    picks = np.flatnonzero(ok & no_controls)[: a.n]   # plain play: no dream-control actions in the window
    assert len(picks) == a.n, f"only {len(picks)} episodes qualify"
    out = []
    for i in picks:
        ep = episode(sh, int(i))
        acts = np.asarray(ep["actions"][: a.steps], np.int32)
        r = replay_jit(jnp.asarray(ep["world_keys"]), jnp.asarray(ep["episode_keys"]), jnp.asarray(acts))
        frames = np.asarray(r["frame"]).astype(np.uint8)              # [T+1, 63, 63, 3]
        st = state_vector(np.asarray(r["vitals"][K - 1]).astype(int), np.asarray(r["inventory"][K - 1]).astype(int))
        out.append({"name": f"eval episode {int(i)} (expert)", "frames_png": png_strip(frames),
                    "actions": acts.tolist(), "state": st.tolist(),
                    "positions": np.asarray(r["position"][:K]).astype(int).tolist()})   # [K, 2], for the map memory
        print(f"episode {i}: {len(acts)} steps, return {float(ep['return_']):.1f}", flush=True)
    p = pathlib.Path(a.out)
    p.write_text(json.dumps({"note": "Real Craftax-Classic recordings (held-out eval worlds, expert player); frames are a "
                                     "PNG strip of [T+1] 63x63 frames, frame t is the state after actions[:t].",
                             "context": K, "replays": out}))
    print(f"wrote {p} ({p.stat().st_size / 1e3:.0f} kB)")


if __name__ == "__main__":
    main()
