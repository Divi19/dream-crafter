"""The dream as a batched environment for the practicer (Step 7).

B players dream in parallel on the GPU. Each starts from K real frames of the frame cache (any episode of the
dataset, at a random time), with the real HUD numbers, the K-1 real actions before and (map memory) the real
positions. Then every step takes one action per player and returns the next dream frame, the scoreboard's predicted
reward and the probability that the game ended. Mirrors DreamModel.dream (world_model/dream.py), but stepwise.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from dreamcrafter.world_model.hud import HUD_TOP, atlas
from dreamcrafter.world_model.memory import MapMemory, apply_move
from dreamcrafter.world_model.model import sample_next


class GpuHud:
    """compose_hud on the GPU: the 16 numbers [B, 16] -> HUD rows [B, 3, 14, 63] in [-1, 1]."""

    def __init__(self, device):
        base, tiles, positions = atlas()
        self.base = torch.as_tensor(base, device=device).permute(2, 0, 1).float() / 127.5 - 1      # [3, 14, 63]
        self.tiles = torch.as_tensor(tiles, device=device).permute(0, 1, 4, 2, 3).float() / 127.5 - 1  # [16, 10, 3, 7, 7]
        self.positions = positions

    def __call__(self, values: torch.Tensor) -> torch.Tensor:
        v = values.clamp(0, 9).long()
        out = self.base.expand(v.shape[0], -1, -1, -1).clone()
        for slot, (r, c) in enumerate(self.positions):
            out[:, :, r * 7:(r + 1) * 7, c * 7:(c + 1) * 7] = self.tiles[slot][v[:, slot]]
        return out


class StartSampler:
    """Random start contexts (K real frames, HUD numbers at the last one, K-1 actions, K positions) from a frame cache."""

    def __init__(self, cache_dir: str | Path, K: int, seed: int = 0, start_window: int | None = None):
        """start_window: only start in the first `start_window` steps of each episode (1 = at the very start, where
        every achievement is still to be earned); None = anywhere in the episode."""
        d = Path(cache_dir)
        meta = json.loads((d / "meta.json").read_text())
        self.frames = np.load(d / "frames.npy", mmap_mode="r")
        self.state = np.load(d / "state.npy", mmap_mode="r")
        self.action = np.load(d / "action.npy", mmap_mode="r")
        self.pos = np.load(d / "pos.npy", mmap_mode="r") if (d / "pos.npy").exists() else None
        starts, frames_per_ep = np.array(meta["starts"]), np.array(meta["lengths"]) + 1
        ok = frames_per_ep >= K + 1                     # leave at least one real step after the context
        self.starts, self.n = starts[ok], frames_per_ep[ok] - K
        if start_window is not None:
            self.n = np.minimum(self.n, start_window)
        self.p = self.n / self.n.sum()
        self.K, self.rng = K, np.random.default_rng(seed)

    def next(self, B: int) -> dict:
        e = self.rng.choice(len(self.p), size=B, p=self.p)
        s = np.sort(self.starts[e] + (self.rng.random(B) * self.n[e]).astype(np.int64))
        idx = s[:, None] + np.arange(self.K)[None]
        out = {"frames": np.asarray(self.frames[idx]), "state": np.asarray(self.state[idx[:, -1]]).astype(np.int64),
               "actions": np.asarray(self.action[idx[:, :-1]]).astype(np.int64)}
        if self.pos is not None:
            out["pos"] = np.asarray(self.pos[idx]).astype(np.int64)
        return out


class DreamEnv:
    def __init__(self, den, sb, starts: StartSampler, batch: int, device="cuda", steps: int = 3,
                 mem_mode: str | None = None):
        self.den, self.sb, self.starts, self.B, self.dev, self.steps = den.eval(), sb.eval(), starts, batch, device, steps
        self.K, self.Ks = den.cfg.context, sb.context
        self.memory = den.cfg.memory
        self.mem_mode = mem_mode or den.cfg.mem_mode
        self.hud = GpuHud(device)

    @torch.no_grad()
    def reset(self) -> torch.Tensor:
        st = self.starts.next(self.B)
        f = torch.as_tensor(st["frames"], device=self.dev).permute(0, 1, 4, 2, 3).float() / 127.5 - 1   # [B, K, 3, 63, 63]
        self.frames = f
        self.state = torch.as_tensor(st["state"], device=self.dev)
        self.acts = torch.as_tensor(st["actions"], device=self.dev)                                     # [B, K-1]
        self.mem = None
        if self.memory:
            p = torch.as_tensor(st["pos"], device=self.dev)
            self.mem = MapMemory(self.B, self.dev, mode=self.mem_mode)
            for j in range(self.K):
                self.mem.write(f[:, j], p[:, j])
            self.pos = p[:, -1]
        return self.obs()

    def obs(self) -> torch.Tensor:
        """The agent's view: the last 2 frames, [B, 6, 63, 63] in [-1, 1]."""
        return self.frames[:, -2:].reshape(self.B, 6, 63, 63)

    @torch.no_grad()
    def step(self, a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """a [B] game actions -> (obs, reward [B], p_end [B])."""
        B, K = self.B, self.K
        a = a.to(self.dev).long()
        act_win = torch.cat([self.acts[:, -(K - 1):], a[:, None]], 1)
        obs_sb = self.frames[:, -self.Ks:].reshape(B, 3 * self.Ks, 63, 63)
        with torch.autocast("cuda", dtype=torch.float16, enabled=str(self.dev).startswith("cuda")):
            o = self.sb(obs_sb, a, self.state)
            nxt = o["next_state"].argmax(-1)
            reward, p_end = o["reward"].float(), torch.sigmoid(o["end"].float())
            obs = self.frames[:, -K:].reshape(B, 3 * K, 63, 63)
            if self.mem is not None:
                self.pos = apply_move(self.pos, o["move"].argmax(-1))
                obs = torch.cat([self.mem.read(self.pos), obs], 1)
            x = sample_next(self.den, obs, act_win, self.state, steps=self.steps).float()
        x[:, :, HUD_TOP:] = self.hud(nxt)
        if self.mem is not None:
            self.mem.write(x, self.pos)
        self.frames = torch.cat([self.frames[:, 1:], x[:, None]], 1)
        self.acts = torch.cat([self.acts[:, 1:], a[:, None]], 1)
        self.state = nxt
        return self.obs(), reward, p_end
