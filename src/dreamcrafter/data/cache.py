"""On-disk frame cache for world-model training (one Colab session; rebuilt per session in ~minutes).

Whole episodes are re-rendered on the GPU from the dataset shards and streamed into flat
memory-mapped arrays, in episode order:

    frames  uint8  [N, 63, 63, 3]
    state   int8   [N, 16]   scoreboard numbers shown in the HUD (dreamcrafter.world_model.hud order)
    light   float16[N]
    action  int8   [N]       action taken AFTER frame i (-1 on an episode's last frame)
    reward  float16[N]       reward of that transition
    done    bool   [N]       True if that transition ended the episode
    meta.json                episode start offsets and lengths (frames per episode = length + 1)

ClipSampler draws clips of L consecutive frames from inside one episode, so clip frame t+1 is the
game's response to clip action t.
"""

from __future__ import annotations

import json
import time
from functools import lru_cache
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from dreamcrafter.data.replay import get_env, get_renderer, prepare, reset, step_key
from dreamcrafter.env.dream_controls import step_with_controls

BUCKETS = (128, 256, 512, 1024, 2048, 4096, 10_000)


@lru_cache(maxsize=None)
def make_episode_renderer(T: int):
    """jit(vmap(fn(world_key, episode_key, scenario, actions[T]))) -> frames [T+1], state [T+1, 16],
    light [T+1], reward [T], done [T]. Lighter than the full label renderer."""
    prepare()
    env, params = get_env()
    render = get_renderer()

    def obs(s):
        inv = s.inventory
        st = jnp.stack([s.player_health, s.player_food, s.player_drink, s.player_energy,
                        inv.wood, inv.stone, inv.coal, inv.iron, inv.diamond, inv.sapling,
                        inv.wood_pickaxe, inv.stone_pickaxe, inv.iron_pickaxe,
                        inv.wood_sword, inv.stone_sword, inv.iron_sword]).clip(0, 9).astype(jnp.int8)
        return render(s), st, jnp.asarray(s.light_level, jnp.float16)

    def one(wk, ek, sc, actions):
        s0 = reset(wk, ek, sc)

        def body(s, xs):
            t, a = xs
            _, s, r, d, _ = step_with_controls(env, step_key(ek, t), s, a, params)
            return s, (*obs(s), r.astype(jnp.float16), d)

        _, (f, st, li, r, d) = jax.lax.scan(body, s0, (jnp.arange(T), actions))
        f0, st0, li0 = obs(s0)
        return (jnp.concatenate([f0[None], f]), jnp.concatenate([st0[None], st]),
                jnp.concatenate([li0[None], li]), r, d)

    return jax.jit(jax.vmap(one))


def build_cache(shards: list[dict], out_dir: str | Path, max_frames: int, seed: int = 0,
                frame_budget: int = 200_000, log=print) -> dict:
    """Render episodes (chosen in proportion to length, i.e. uniformly over frames) until max_frames."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    ep = {k: np.concatenate([s[k] for s in shards]) for k in ["world_keys", "episode_keys", "scenario", "length"]}
    acts = [s["actions_flat"][s["offsets"][i]:s["offsets"][i + 1]] for s in shards for i in range(len(s["length"]))]
    order = rng.choice(len(acts), size=len(acts), replace=False, p=ep["length"] / ep["length"].sum())
    total, pick = 0, []
    for i in order:
        if total >= max_frames:
            break
        pick.append(i)
        total += int(ep["length"][i]) + 1
    pick = np.array(pick)
    N = int(sum(ep["length"][i] + 1 for i in pick))
    mm = {
        "frames": np.lib.format.open_memmap(out / "frames.npy", "w+", np.uint8, (N, 63, 63, 3)),
        "state": np.lib.format.open_memmap(out / "state.npy", "w+", np.int8, (N, 16)),
        "light": np.lib.format.open_memmap(out / "light.npy", "w+", np.float16, (N,)),
        "action": np.lib.format.open_memmap(out / "action.npy", "w+", np.int8, (N,)),
        "reward": np.lib.format.open_memmap(out / "reward.npy", "w+", np.float16, (N,)),
        "done": np.lib.format.open_memmap(out / "done.npy", "w+", np.bool_, (N,)),
    }
    bucket_of = np.searchsorted(np.array(BUCKETS), ep["length"][pick])
    starts, lengths, ep_ids, cursor, t0 = [], [], [], 0, time.time()
    for bi, T in enumerate(BUCKETS):
        sel = pick[bucket_of == bi]
        group = max(1, frame_budget // (T + 1))
        for g in range(0, len(sel), group):
            idx = sel[g:g + group]
            a = np.zeros((len(idx), T), np.int32)
            for j, i in enumerate(idx):
                a[j, :len(acts[i])] = acts[i][:T]
            f, st, li, r, d = jax.device_get(make_episode_renderer(T)(
                jnp.asarray(ep["world_keys"][idx]), jnp.asarray(ep["episode_keys"][idx]),
                jnp.asarray(ep["scenario"][idx], jnp.int32), jnp.asarray(a)))
            for j, i in enumerate(idx):
                L = int(ep["length"][i])
                sl = slice(cursor, cursor + L + 1)
                mm["frames"][sl], mm["state"][sl], mm["light"][sl] = f[j, :L + 1], st[j, :L + 1], li[j, :L + 1]
                mm["action"][sl] = np.concatenate([acts[i][:L], [-1]]).astype(np.int8)
                mm["reward"][sl] = np.concatenate([r[j, :L], [0]])
                mm["done"][sl] = np.concatenate([d[j, :L], [False]])
                starts.append(cursor)
                lengths.append(L)
                ep_ids.append(int(i))
                cursor += L + 1
        if len(sel):
            log(f"cache: episodes <= {T} steps: {len(sel)} rendered | {cursor:,}/{N:,} frames | "
                f"{(time.time() - t0) / 60:.1f} min")
    for m in mm.values():
        m.flush()
    meta = {"n_frames": N, "episodes": len(starts), "starts": starts, "lengths": lengths,
            "episode_index": ep_ids, "seed": seed}
    (out / "meta.json").write_text(json.dumps(meta))
    log(f"cache ready: {N:,} frames from {len(starts)} episodes, "
        f"{mm['frames'].nbytes / 1e9:.1f} GB, {(time.time() - t0) / 60:.1f} min")
    return meta


class ClipSampler:
    """Random clips of `length` consecutive frames from one episode of a cache directory."""

    def __init__(self, cache_dir: str | Path, length: int, batch: int, seed: int = 0):
        d = Path(cache_dir)
        self.meta = json.loads((d / "meta.json").read_text())
        self.a = {k: np.load(d / f"{k}.npy", mmap_mode="r") for k in ["frames", "state", "light", "action", "reward", "done"]}
        self.length, self.batch, self.rng = length, batch, np.random.default_rng(seed)
        starts = np.array(self.meta["starts"])
        frames_per_ep = np.array(self.meta["lengths"]) + 1
        n_clips = np.maximum(frames_per_ep - length + 1, 0)
        ok = n_clips > 0
        self.starts, self.n_clips = starts[ok], n_clips[ok]
        self.p = self.n_clips / self.n_clips.sum()

    def next(self) -> dict:
        e = self.rng.choice(len(self.p), size=self.batch, p=self.p)
        s = self.starts[e] + (self.rng.random(self.batch) * self.n_clips[e]).astype(np.int64)
        idx = s[:, None] + np.arange(self.length)[None]
        out = {k: np.asarray(v[idx]) for k, v in self.a.items()}
        out["action"] = out["action"][:, :-1].astype(np.int64)   # action t leads from frame t to t+1
        out["reward"], out["done"] = out["reward"][:, :-1].astype(np.float32), out["done"][:, :-1]
        return out
