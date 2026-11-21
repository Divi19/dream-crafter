"""Referee: reads a Craftax-Classic frame (63x63 RGB) and returns what is on screen.

The frame is a 9x9 grid of 7x7-pixel tiles: rows 0-6 are the map around the player, rows 7-8
the HUD (vitals and inventory). The network keeps that structure: a small full-resolution
conv stem, a stride-7 conv that turns each tile into one feature vector, residual 3x3 conv
blocks over the 9x9 tile grid (context helps at night, when far tiles are noisy), then heads:

    block  [B, 17, 7, 9]  block type per map tile (Craftax BlockType 0-16)
    mob    [B, 5, 7, 9]   creature per map tile (none, zombie, cow, skeleton, arrow)
    inventory [B, 12, 10] count 0-9 for each inventory item
    vitals    [B, 4, 10]  health, food, drink, energy 0-9
    direction [B, 4]      player facing (Craftax directions 1-4: left, right, up, down)
    sleeping  [B]         logit
    light     [B]         daylight level 0-1 (regression)

It is used to score dream frames, so it is trained only on real frames, and judged on
held-out (evaluation-world) real frames before we trust it.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

N_BLOCKS, N_MOBS, N_INV, N_VITALS, MAX_COUNT = 17, 5, 12, 4, 10
TILE, GRID = 7, 9


class ResBlock(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.n1, self.c1 = nn.GroupNorm(8, c), nn.Conv2d(c, c, 3, padding=1)
        self.n2, self.c2 = nn.GroupNorm(8, c), nn.Conv2d(c, c, 3, padding=1)

    def forward(self, x):
        h = self.c1(F.gelu(self.n1(x)))
        return x + self.c2(F.gelu(self.n2(h)))


class Referee(nn.Module):
    def __init__(self, stem: int = 32, width: int = 128, depth: int = 4):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, stem, 3, padding=1), nn.GELU(),
            nn.Conv2d(stem, stem, 3, padding=1), nn.GELU(),
        )
        self.tile = nn.Conv2d(stem, width, TILE, stride=TILE)  # 63x63 -> 9x9
        self.pos = nn.Parameter(torch.zeros(1, width, GRID, GRID))
        self.blocks = nn.Sequential(*[ResBlock(width) for _ in range(depth)])
        self.norm = nn.GroupNorm(8, width)
        self.block_head = nn.Conv2d(width, N_BLOCKS, 1)
        self.mob_head = nn.Conv2d(width, N_MOBS, 1)
        hud = 2 * GRID * width
        self.hud_head = nn.Sequential(nn.Linear(hud, 512), nn.GELU(), nn.Linear(512, (N_INV + N_VITALS) * MAX_COUNT))
        self.global_head = nn.Sequential(nn.Linear(width, 128), nn.GELU(), nn.Linear(128, 4 + 1 + 1))

    @staticmethod
    def prep(frames: torch.Tensor) -> torch.Tensor:
        """uint8 [..., 63, 63, 3] -> float [N, 3, 63, 63] in [0, 1]."""
        x = frames.reshape(-1, 63, 63, 3).permute(0, 3, 1, 2).float() / 255.0
        return x

    def forward(self, frames: torch.Tensor) -> dict:
        x = self.prep(frames)
        h = self.blocks(self.tile(self.stem(x)) + self.pos)
        h = F.gelu(self.norm(h))
        map_h, hud_h = h[:, :, :7], h[:, :, 7:]
        hud = self.hud_head(hud_h.flatten(1)).view(-1, N_INV + N_VITALS, MAX_COUNT)
        g = self.global_head(map_h.mean((2, 3)))
        return {
            "block": self.block_head(map_h), "mob": self.mob_head(map_h),
            "inventory": hud[:, :N_INV], "vitals": hud[:, N_INV:],
            "direction": g[:, :4], "sleeping": g[:, 4], "light": torch.sigmoid(g[:, 5]),
        }

    @torch.no_grad()
    def read(self, frames: torch.Tensor) -> dict:
        """Hard readout of frames (any leading dims): argmax classes + confidences."""
        lead = frames.shape[:-3]
        o = self.forward(frames)
        pb, pm = o["block"].softmax(1), o["mob"].softmax(1)
        out = {
            "block": pb.argmax(1), "block_conf": pb.max(1).values,
            "mob": pm.argmax(1), "mob_conf": pm.max(1).values,
            "inventory": o["inventory"].argmax(-1), "vitals": o["vitals"].argmax(-1),
            "direction": o["direction"].argmax(-1) + 1, "sleeping": o["sleeping"] > 0, "light": o["light"],
        }
        return {k: v.reshape(*lead, *v.shape[1:]) for k, v in out.items()}


def loss_fn(out: dict, lab: dict) -> tuple[torch.Tensor, dict]:
    """lab: torch tensors flattened to [N, ...]: local_map [N,7,9], local_mobs [N,7,9], inventory [N,12],
    vitals [N,4], direction [N] (1-4), sleeping [N], light [N]."""
    losses = {
        "block": F.cross_entropy(out["block"], lab["local_map"].long()),
        "mob": F.cross_entropy(out["mob"], lab["local_mobs"].long()),
        "inventory": F.cross_entropy(out["inventory"].reshape(-1, MAX_COUNT), lab["inventory"].long().clamp(0, 9).reshape(-1)),
        "vitals": F.cross_entropy(out["vitals"].reshape(-1, MAX_COUNT), lab["vitals"].long().clamp(0, 9).reshape(-1)),
        "direction": F.cross_entropy(out["direction"], (lab["direction"].long() - 1).clamp(0, 3)),
        "sleeping": F.binary_cross_entropy_with_logits(out["sleeping"], lab["sleeping"].float()),
        "light": 10.0 * F.mse_loss(out["light"], lab["light"].float()),
    }
    return sum(losses.values()), {k: float(v.detach()) for k, v in losses.items()}
