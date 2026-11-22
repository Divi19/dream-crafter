"""The dream as a batched RL environment for the practicer (plan section 3.4, DIAMOND-style imagination RL).

Everything stays on the device: frames, scoreboard numbers, action history, episode counters, the
start pool and the HUD atlas. A step does no host copies (no .cpu(), .item() or numpy), so the
dream's throughput is the only cost.

One step, for all envs at once:
    1. scoreboard(last K frames, numbers, action) -> next numbers, reward, P(end)
    2. denoiser (Euler sampler, residual mode) -> next frame
    3. HUD rows of the new frame drawn from the predicted numbers (TorchHud, on the device)
    4. done = P(end) > threshold (or sampled), or health 0; truncated = horizon reached
    5. finished envs are reset from the start pool (real frames from dataset v0)

    env = DreamEnv(den, sb, StartPool.from_cache(cache_dir, 4096, context=4), num_envs=512)
    obs = env.reset()                                  # uint8 [N, F, 63, 63, 3]
    obs, reward, done, truncated, info = env.step(actions)   # actions long [N] in 0..16
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from dreamcrafter.world_model.hud import HUD_TOP, N_VALUES, TILE
from dreamcrafter.world_model.model import DreamConfig, DreamDenoiser, sample_next
from dreamcrafter.world_model.scoreboard import Scoreboard


def u8_to_model(x_u8: torch.Tensor) -> torch.Tensor:
    """uint8 [..., 63, 63, 3] -> float [..., 3, 63, 63] in [-1, 1] (same as world_model.dream.to_model)."""
    return x_u8.movedim(-1, -3).float() / 127.5 - 1


def model_to_u8(x: torch.Tensor) -> torch.Tensor:
    """float [..., 3, 63, 63] in [-1, 1] -> uint8 [..., 63, 63, 3], on the same device."""
    return ((x.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8).movedim(-3, -1)


class TorchHud:
    """dreamcrafter.world_model.hud.compose_hud on the device: values [N, 16] long -> HUD [N, 3, 14, 63] in [-1, 1]."""

    def __init__(self, base: np.ndarray, tiles: np.ndarray, positions: list, device):
        self.base = u8_to_model(torch.as_tensor(np.array(base), device=device))               # [3, 14, 63]
        self.tiles = u8_to_model(torch.as_tensor(np.array(tiles), device=device))             # [16, 10, 3, 7, 7]
        self.positions = [(int(r), int(c)) for r, c in positions]

    @classmethod
    def from_game(cls, device):
        from dreamcrafter.world_model.hud import atlas
        return cls(*atlas(), device=device)

    def __call__(self, values: torch.Tensor) -> torch.Tensor:
        v = values.clamp(0, N_VALUES - 1)
        out = self.base.expand(len(v), *self.base.shape).clone()
        for slot, (r, c) in enumerate(self.positions):
            out[:, :, r * TILE:(r + 1) * TILE, c * TILE:(c + 1) * TILE] = self.tiles[slot, v[:, slot]]
        return out


class StartPool:
    """Real starting points for dream episodes, kept on the device.

    frames  uint8 [P, K, 63, 63, 3]  K consecutive real frames; the agent's episode starts at the last one
    state   long  [P, 16]            scoreboard numbers at the last frame
    actions long  [P, K-1]           the actions between the K frames (action i leads from frame i to i+1)
    """

    def __init__(self, frames, state, actions, device):
        self.frames = torch.as_tensor(np.asarray(frames), device=device)
        self.state = torch.as_tensor(np.asarray(state), device=device).long()
        self.actions = torch.as_tensor(np.asarray(actions), device=device).long()
        self.size, self.context = self.frames.shape[0], self.frames.shape[1]

    @classmethod
    def from_cache(cls, cache_dir: str | Path, size: int, context: int = 4, mode: str = "anywhere",
                   seed: int = 0, device="cuda"):
        """mode "anywhere": windows drawn uniformly over all frames of the cache (DIAMOND resets from its
        replay buffer the same way, and it shows the agent later-game states such as stone tools);
        "episode_start": the first K frames of randomly chosen episodes (like a fresh real game)."""
        d = Path(cache_dir)
        meta = json.loads((d / "meta.json").read_text())
        rng = np.random.default_rng(seed)
        starts, lengths = np.array(meta["starts"]), np.array(meta["lengths"]) + 1
        ok = lengths >= context
        starts, lengths = starts[ok], lengths[ok]
        if mode == "episode_start":
            first = starts[rng.integers(0, len(starts), size)]
        elif mode == "anywhere":
            n = lengths - context + 1
            e = rng.choice(len(starts), size=size, p=n / n.sum())
            first = starts[e] + (rng.random(size) * n[e]).astype(np.int64)
        else:
            raise ValueError(mode)
        idx = np.sort(first)[:, None] + np.arange(context)[None]
        a = {k: np.load(d / f"{k}.npy", mmap_mode="r") for k in ["frames", "state", "action"]}
        return cls(a["frames"][idx], a["state"][idx[:, -1]].astype(np.int64),
                   a["action"][idx[:, :-1]].astype(np.int64), device)


@dataclass
class DreamEnvConfig:
    num_envs: int = 512
    frame_stack: int = 1          # frames the agent sees (<= the dream's context)
    horizon: int = 256            # dream episodes are cut (truncated, not ended) after this many steps
    sampler_steps: int = 3        # Euler steps per frame
    end_threshold: float = 0.5    # done when P(end) > threshold (ignored if sample_end)
    sample_end: bool = False      # draw done ~ Bernoulli(P(end)) instead of thresholding
    done_on_zero_health: bool = True
    reward_quantum: float = 0.1   # Craftax-Classic rewards are multiples of 0.1; 0 keeps the raw regression
    amp: bool = True              # bf16 autocast on CUDA (the dream was trained in bf16)
    seed: int = 0


class DreamEnv:
    def __init__(self, den: DreamDenoiser, sb: Scoreboard, pool: StartPool, cfg: DreamEnvConfig | None = None,
                 hud: TorchHud | None = None, device: str = "cuda"):
        self.cfg = cfg = cfg or DreamEnvConfig()
        self.den, self.sb, self.pool, self.device = den.eval(), sb.eval(), pool, device
        self.K = den.cfg.context
        assert pool.context == self.K, "start pool context must match the dream's"
        assert cfg.frame_stack <= self.K
        self.hud = hud or TorchHud.from_game(device)
        self.gen = torch.Generator(device=device)
        self.gen.manual_seed(cfg.seed)
        self.N = cfg.num_envs
        self.amp = cfg.amp and str(device).startswith("cuda")

    # ---- internals -------------------------------------------------------------------------------
    def _draw(self, n: int):
        i = torch.randint(0, self.pool.size, (n,), device=self.device, generator=self.gen)
        return u8_to_model(self.pool.frames[i]), self.pool.state[i], self.pool.actions[i]

    def _obs(self) -> torch.Tensor:
        return model_to_u8(self.frames[:, -self.cfg.frame_stack:])

    # ---- API -------------------------------------------------------------------------------------
    def reset(self) -> torch.Tensor:
        self.frames, self.state, self.act_hist = self._draw(self.N)          # [N,K,3,H,W], [N,16], [N,K-1]
        self.t = torch.zeros(self.N, dtype=torch.long, device=self.device)
        self.ep_ret = torch.zeros(self.N, device=self.device)
        return self._obs()

    @torch.no_grad()
    def step(self, actions: torch.Tensor):
        """actions long [N] (0..16). Returns obs uint8 [N, F, 63, 63, 3] (already reset where done),
        reward [N], done [N] bool (the game ended), truncated [N] bool (horizon reached), and info with
        final_obs (obs before the reset; for bootstrapping truncated episodes), ep_return / ep_length
        (valid where done | truncated) and p_end."""
        cfg, N, K = self.cfg, self.N, self.K
        a = actions.to(self.device).long()
        obs_ctx = self.frames.reshape(N, 3 * K, 63, 63)
        act_win = torch.cat([self.act_hist, a[:, None]], 1)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp):
            nxt_state, reward, p_end = self.sb.predict(obs_ctx, a, self.state)
            x = sample_next(self.den, obs_ctx, act_win, self.state, steps=cfg.sampler_steps,
                            last_frame=self.frames[:, -1], generator=self.gen)
        x = x.float().clone()
        x[..., HUD_TOP:, :] = self.hud(nxt_state)
        reward, p_end = reward.float(), p_end.float()
        if cfg.reward_quantum > 0:
            reward = torch.round(reward / cfg.reward_quantum) * cfg.reward_quantum

        self.frames = torch.cat([self.frames[:, 1:], x[:, None]], 1)
        self.state, self.act_hist = nxt_state, act_win[:, 1:]
        self.t += 1
        self.ep_ret += reward
        if cfg.sample_end:
            done = torch.rand(N, device=self.device, generator=self.gen) < p_end
        else:
            done = p_end > cfg.end_threshold
        if cfg.done_on_zero_health:
            done |= self.state[:, 0] <= 0
        truncated = (self.t >= cfg.horizon) & ~done
        info = {"final_obs": self._obs(), "ep_return": self.ep_ret.clone(), "ep_length": self.t.clone(), "p_end": p_end}

        fin = done | truncated
        f0, s0, a0 = self._draw(N)                                            # fixed shapes: no host sync
        self.frames = torch.where(fin.view(-1, 1, 1, 1, 1), f0, self.frames)
        self.state = torch.where(fin[:, None], s0, self.state)
        self.act_hist = torch.where(fin[:, None], a0, self.act_hist)
        self.t = torch.where(fin, torch.zeros_like(self.t), self.t)
        self.ep_ret = torch.where(fin, torch.zeros_like(self.ep_ret), self.ep_ret)
        return self._obs(), reward, done, truncated, info


def load_dream(weights_path: str | Path, device: str = "cuda") -> tuple[DreamDenoiser, Scoreboard]:
    """weights_<step>.pt from world_model.train -> (denoiser, scoreboard) in eval mode."""
    st = torch.load(weights_path, map_location=device)
    dcfg = DreamConfig(**st["config"]["dream"])
    den, sb = DreamDenoiser(dcfg).to(device), Scoreboard(dcfg.context, dcfg.num_actions).to(device)
    den.load_state_dict(st["den"]); sb.load_state_dict(st["sb"])
    return den.eval(), sb.eval()


def env_config_dict(cfg: DreamEnvConfig) -> dict:
    return asdict(cfg)
