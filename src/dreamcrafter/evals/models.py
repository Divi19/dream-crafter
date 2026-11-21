"""Models the evaluation suite can score. A model maps (context frames, actions) -> future frames:

    model.rollout(ctx_frames [B, K, 63, 63, 3] uint8, actions [B, K - 1 + T] int, case) -> [B, T, 63, 63, 3] uint8

Reference models used to validate the tests before any dream exists:
    Oracle         the real future frames (upper bound: only referee mistakes remain)
    CopyLast       the world freezes on the last context frame (a "dream" with no dynamics)
    Corrupt(...)   the oracle with a specific defect each test is meant to catch
"""

from __future__ import annotations

import numpy as np

TILE = 7


class Oracle:
    name = "oracle"

    def rollout(self, ctx_frames, actions, case):
        K = ctx_frames.shape[1]
        T = actions.shape[1] - (K - 1)
        return case["real"]["frame"][:, K:K + T]


class CopyLast:
    name = "copy_last"

    def rollout(self, ctx_frames, actions, case):
        T = actions.shape[1] - (ctx_frames.shape[1] - 1)
        return np.repeat(ctx_frames[:, -1:], T, axis=1)


class Corrupt:
    """Oracle frames with one defect:
    noise        gaussian pixel noise whose strength grows with time (blur/drift-like decay)
    melt         map tiles get shuffled with probability growing with time (terrain not persistent)
    freeze_hud   the HUD (inventory/vitals rows) stays as in the last context frame
    diamonds     a diamond tile is pasted onto a random map tile with probability p per frame
    """

    def __init__(self, kind: str, strength: float = 1.0, seed: int = 0):
        self.kind, self.strength, self.rng = kind, strength, np.random.default_rng(seed)
        self.name = f"corrupt_{kind}"

    def rollout(self, ctx_frames, actions, case):
        f = Oracle().rollout(ctx_frames, actions, case).copy()
        B, T = f.shape[:2]
        ramp = np.linspace(0, 1, T)[None, :, None, None, None] if T > 1 else np.ones((1, 1, 1, 1, 1))
        if self.kind == "noise":
            n = self.rng.normal(0, 60 * self.strength, f.shape) * ramp
            f = np.clip(f.astype(np.float32) + n, 0, 255).astype(np.uint8)
        elif self.kind == "melt":
            for b in range(B):
                for t in range(T):
                    p = self.strength * (t + 1) / T
                    tiles = [(r, c) for r in range(7) for c in range(9) if (r, c) != (3, 4)]
                    sel = [x for x in tiles if self.rng.random() < p * 0.5]
                    perm = self.rng.permutation(len(sel))
                    src = [f[b, t, r * TILE:(r + 1) * TILE, c * TILE:(c + 1) * TILE].copy() for r, c in sel]
                    for (r, c), k in zip(sel, perm):
                        f[b, t, r * TILE:(r + 1) * TILE, c * TILE:(c + 1) * TILE] = src[k]
        elif self.kind == "freeze_hud":
            f[:, :, 7 * TILE:] = ctx_frames[:, -1:, 7 * TILE:]
        elif self.kind == "diamonds":
            tex = diamond_tile()
            for b in range(B):
                for t in range(T):
                    if self.rng.random() < 0.2 * self.strength:
                        r, c = self.rng.integers(0, 7), self.rng.integers(0, 9)
                        if (r, c) != (3, 4):
                            f[b, t:, r * TILE:(r + 1) * TILE, c * TILE:(c + 1) * TILE] = tex
        else:
            raise ValueError(self.kind)
        return f


_DIAMOND = None


def diamond_tile() -> np.ndarray:
    """The 7x7 diamond block texture as Craftax renders it in daylight (cut from a rendered frame)."""
    global _DIAMOND
    if _DIAMOND is None:
        import jax

        from dreamcrafter.data.replay import get_env, get_renderer, labels, reset
        from dreamcrafter.env.dream_controls import drop_diamond

        env, params = get_env()
        for seed in range(20):
            s = drop_diamond(reset(jax.random.PRNGKey(seed), jax.random.PRNGKey(1), 0), None, params)
            lm = np.asarray(labels(s)["local_map"])
            hits = np.argwhere(lm == 10)
            if len(hits) and float(s.light_level) >= 0.5:
                r, c = hits[0]
                fr = np.asarray(get_renderer()(s))
                _DIAMOND = fr[r * TILE:(r + 1) * TILE, c * TILE:(c + 1) * TILE].copy()
                break
    return _DIAMOND
