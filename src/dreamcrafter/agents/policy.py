"""The Step 7 agent network, shared by the copier (behaviour cloning) and the practicer (actor-critic in the dream).

Both see exactly what a player sees: the last 2 frames (63x63 RGB, HUD included, the newest last), and choose
one of the 17 real game actions (dream controls 17-19 are never available to agents). A small CNN feeds a policy
head (17 logits) and a value head (used by the practicer only; the copier ignores it).
"""

from __future__ import annotations

import torch
from torch import nn

N_ACTIONS = 17            # Craftax-Classic game actions; dream controls are excluded
FRAMES = 2                # frames stacked as the observation (oldest first)


def to_obs(frames_u8: torch.Tensor) -> torch.Tensor:
    """uint8 frames [B, FRAMES, 63, 63, 3] (HWC, as rendered) -> float [B, 3*FRAMES, 63, 63] in [-1, 1]."""
    B = frames_u8.shape[0]
    return frames_u8.permute(0, 1, 4, 2, 3).reshape(B, -1, 63, 63).float() / 127.5 - 1


class Policy(nn.Module):
    def __init__(self, width: int = 32, hidden: int = 512):
        super().__init__()
        c = width

        def block(i, o, s):
            return nn.Sequential(nn.Conv2d(i, o, 3, s, 1), nn.GroupNorm(8, o), nn.SiLU(),
                                 nn.Conv2d(o, o, 3, 1, 1), nn.GroupNorm(8, o), nn.SiLU())

        self.cnn = nn.Sequential(block(3 * FRAMES, c, 1), block(c, 2 * c, 2), block(2 * c, 4 * c, 2),
                                 block(4 * c, 4 * c, 2), nn.AdaptiveAvgPool2d(4), nn.Flatten())   # 63 -> 32 -> 16 -> 8 -> 4
        self.mlp = nn.Sequential(nn.Linear(4 * c * 16, hidden), nn.SiLU())
        self.pi = nn.Linear(hidden, N_ACTIONS)
        self.v = nn.Linear(hidden, 1)
        nn.init.zeros_(self.pi.weight); nn.init.zeros_(self.pi.bias)       # start uniform over actions
        nn.init.zeros_(self.v.weight); nn.init.zeros_(self.v.bias)

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """obs [B, 3*FRAMES, 63, 63] in [-1, 1] -> (logits [B, 17], value [B])."""
        z = self.mlp(self.cnn(obs))
        return self.pi(z), self.v(z).squeeze(-1)

    @torch.no_grad()
    def act(self, obs: torch.Tensor, greedy: bool = False, generator=None) -> torch.Tensor:
        logits, _ = self(obs)
        if greedy:
            return logits.argmax(-1)
        return torch.multinomial(torch.softmax(logits.float(), -1), 1, generator=generator).squeeze(-1)


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())
