"""The agent network shared by the copier and the practicer (plan section 3.4: same network, same
observations, only the 17 real game actions).

Observation: the last `frame_stack` 63x63 RGB frames as uint8 [B, F, 63, 63, 3], exactly what the
game renders (the HUD rows show health, food, drink, energy and the inventory). The same tensor
layout comes from the frame cache (copier), the dream env (practicer) and the real game (eval).

Network: a tile-aware CNN. Craftax draws the world as 7x7-pixel tiles, so a stride-7 convolution
gives one vector per tile (a 9x9 grid), followed by two 3x3 convolutions, an MLP torso and separate
policy / value heads. The copier only trains the policy head; the value head is there so both agents
have the same parameter set.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import nn

from dreamcrafter.env.dream_controls import NUM_REAL_ACTIONS


@dataclass
class PolicyConfig:
    frame_stack: int = 1
    num_actions: int = NUM_REAL_ACTIONS
    width: int = 64
    hidden: int = 512


def _ortho(layer: nn.Module, gain: float) -> nn.Module:
    nn.init.orthogonal_(layer.weight, gain)
    nn.init.zeros_(layer.bias)
    return layer


class PixelPolicy(nn.Module):
    def __init__(self, cfg: PolicyConfig | None = None):
        super().__init__()
        self.cfg = cfg = cfg or PolicyConfig()
        c, g = cfg.width, float(np.sqrt(2))
        self.cnn = nn.Sequential(
            _ortho(nn.Conv2d(3 * cfg.frame_stack, c, 3, padding=1), g), nn.ReLU(),
            _ortho(nn.Conv2d(c, c, 7, stride=7), g), nn.ReLU(),            # one vector per 7x7 tile -> 9x9
            _ortho(nn.Conv2d(c, c, 3, padding=1), g), nn.ReLU(),
            _ortho(nn.Conv2d(c, c, 3, padding=1), g), nn.ReLU(),
        )
        self.torso = nn.Sequential(_ortho(nn.Linear(c * 81, cfg.hidden), g), nn.ReLU(),
                                   _ortho(nn.Linear(cfg.hidden, cfg.hidden), g), nn.ReLU())
        self.pi = _ortho(nn.Linear(cfg.hidden, cfg.num_actions), 0.01)
        self.v = _ortho(nn.Linear(cfg.hidden, 1), 1.0)

    @staticmethod
    def prep(obs_u8: torch.Tensor) -> torch.Tensor:
        """uint8 [B, F, 63, 63, 3] -> float [B, 3F, 63, 63] in [-1, 1]."""
        B, F, H, W, C = obs_u8.shape
        return obs_u8.permute(0, 1, 4, 2, 3).reshape(B, F * C, H, W).float() / 127.5 - 1

    def forward(self, obs_u8: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """-> (logits [B, A], value [B])."""
        z = self.torso(self.cnn(self.prep(obs_u8)).flatten(1))
        return self.pi(z), self.v(z).squeeze(-1)

    @torch.no_grad()
    def act(self, obs_u8: torch.Tensor, greedy: bool = False, generator: torch.Generator | None = None):
        logits, value = self(obs_u8)
        if greedy:
            return logits.argmax(-1), value
        return torch.multinomial(torch.softmax(logits.float(), -1), 1, generator=generator).squeeze(-1), value


def save_policy(policy: PixelPolicy, path, **extra) -> None:
    torch.save({"policy": policy.state_dict(), "config": asdict(policy.cfg), **extra}, path)


def load_policy(path, device: str = "cpu") -> PixelPolicy:
    st = torch.load(path, map_location=device)
    p = PixelPolicy(PolicyConfig(**st["config"])).to(device)
    p.load_state_dict(st["policy"])
    return p.eval()


class FrameStack:
    """Keeps the last F frames per env on the device; a reset fills the stack with the first frame."""

    def __init__(self, frame_stack: int):
        self.F, self.buf = frame_stack, None

    def reset(self, frame_u8: torch.Tensor) -> torch.Tensor:          # [B, 63, 63, 3]
        self.buf = frame_u8[:, None].repeat(1, self.F, 1, 1, 1)
        return self.buf

    def push(self, frame_u8: torch.Tensor, reset_mask: torch.Tensor | None = None) -> torch.Tensor:
        self.buf = torch.cat([self.buf[:, 1:], frame_u8[:, None]], 1)
        if reset_mask is not None:
            fresh = frame_u8[:, None].expand_as(self.buf)
            self.buf = torch.where(reset_mask.view(-1, 1, 1, 1, 1), fresh, self.buf)
        return self.buf
