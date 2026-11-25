"""A playable dream: denoiser + scoreboard, rolled out autoregressively.

Each step: the scoreboard predicts the next HUD numbers from the last K frames, the current numbers
and the action; the denoiser draws the next frame conditioned on the same; the HUD rows are then
drawn from the predicted numbers. DreamModel.rollout follows the evaluation-suite interface
(dreamcrafter.evals.models), so the Step 3 tests can score it directly.

Step 6: with a map-memory denoiser, the dream also keeps a position (the real one at the last context
frame, then the scoreboard's predicted moves added up) and a MapMemory: context frames and every dreamed
frame are written at their positions, and the denoiser reads the remembered view at the next position.
A long-context denoiser (context > the cases' context) gets its extra older frames by repeating the first
context frame (exact for the out-and-back cases, which start standing still).
"""

from __future__ import annotations

import numpy as np
import torch

from dreamcrafter.world_model.hud import HUD_TOP, compose_hud, state_vector
from dreamcrafter.world_model.memory import MapMemory, apply_move
from dreamcrafter.world_model.model import DreamDenoiser, sample_next
from dreamcrafter.world_model.scoreboard import Scoreboard


def to_model(frames_u8: np.ndarray | torch.Tensor, device) -> torch.Tensor:
    """uint8 [..., 63, 63, 3] -> float [..., 3, 63, 63] in [-1, 1]."""
    x = torch.as_tensor(np.asarray(frames_u8), device=device)
    return x.movedim(-1, -3).float() / 127.5 - 1


def to_u8(x: torch.Tensor) -> np.ndarray:
    return ((x.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8).movedim(-3, -1).cpu().numpy()


class DreamModel:
    name = "dream"

    def __init__(self, denoiser: DreamDenoiser, scoreboard: Scoreboard, steps: int = 3,
                 warm_start: float | None = None, aug_level: float = 0.0, device: str = "cuda", batch: int = 64,
                 mem_mode: str | None = None):
        self.den, self.sb = denoiser.eval(), scoreboard.eval()
        self.steps, self.warm_start, self.aug_level, self.device, self.batch = steps, warm_start, aug_level, device, batch
        self.mem_mode = mem_mode or denoiser.cfg.mem_mode            # override the write rule at evaluation time
        if warm_start:
            self.name = f"dream_warm{warm_start}"

    @torch.no_grad()
    def dream(self, ctx_frames: np.ndarray, ctx_state: np.ndarray, actions: np.ndarray,
              ctx_pos: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """ctx_frames [B, K, 63, 63, 3] uint8, ctx_state [B, 16] (numbers at the last context frame),
        actions [B, K-1+T], ctx_pos [B, K, 2] (map memory only) -> frames [B, T, 63, 63, 3] uint8, states [B, T, 16]."""
        K = ctx_frames.shape[1]
        T = actions.shape[1] - (K - 1)
        frames = to_model(ctx_frames, self.device)                       # [B, K, 3, H, W]
        state = torch.as_tensor(ctx_state, device=self.device).long()
        acts = torch.as_tensor(actions, device=self.device).long()
        out_f, out_s = [], []
        B = frames.shape[0]
        Kd, Ks = self.den.cfg.context, self.sb.context                   # denoiser / scoreboard context
        if Kd > K:                                                       # long context: pad with the first frame
            frames = torch.cat([frames[:, :1].expand(-1, Kd - K, -1, -1, -1), frames], 1)
        mem, pos = None, None
        if self.den.cfg.memory:
            assert ctx_pos is not None, "the map memory needs the context positions"
            p = torch.as_tensor(ctx_pos, device=self.device).long()
            mem = MapMemory(B, self.device, mode=self.mem_mode)
            for j in range(K):
                mem.write(frames[:, frames.shape[1] - K + j], p[:, j])
            pos = p[:, -1]
        for t in range(T):
            obs = frames[:, -Kd:].reshape(B, 3 * Kd, 63, 63)
            obs_sb = frames[:, -Ks:].reshape(B, 3 * Ks, 63, 63)
            act_win = acts[:, t:t + K]
            nxt_state, _, _ = self.sb.predict(obs_sb, act_win[:, -1], state)
            if mem is not None:
                pos = apply_move(pos, self.sb.predict_move(obs_sb, act_win[:, -1], state))
                obs = torch.cat([mem.read(pos), obs], 1)
            x = sample_next(self.den, obs, act_win, state, steps=self.steps, warm_start=self.warm_start,
                            aug_level=self.aug_level, last_frame=frames[:, -1])
            x = x.clone()
            hud = to_model(compose_hud(nxt_state.cpu().numpy()), self.device)   # [B, 3, 14, 63]
            x[..., HUD_TOP:, :] = hud
            if mem is not None:
                mem.write(x, pos)
            frames = torch.cat([frames[:, -Kd + 1:], x[:, None]], 1)
            state = nxt_state
            out_f.append(to_u8(x))
            out_s.append(nxt_state.cpu().numpy())
        return np.stack(out_f, 1), np.stack(out_s, 1)

    def rollout(self, ctx_frames, actions, case):
        K = ctx_frames.shape[1]
        real = case["real"]
        st = state_vector(real["vitals"][:, K - 1].astype(int), real["inventory"][:, K - 1].astype(int))
        pos = real["position"][:, :K] if "position" in real else None
        outs = []
        for s in range(0, len(ctx_frames), self.batch):
            f, _ = self.dream(ctx_frames[s:s + self.batch], st[s:s + self.batch], actions[s:s + self.batch],
                              None if pos is None else pos[s:s + self.batch])
            outs.append(f)
        return np.concatenate(outs)
