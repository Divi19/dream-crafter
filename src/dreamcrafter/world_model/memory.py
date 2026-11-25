"""Map memory (Step 6, plan option 2 "GPS + photo album"): a pixel map of the world built from the frames
the dream has seen or drawn, indexed by the player's position.

The Craftax-Classic view is 7 x 9 tiles of 7 px (map rows 0..48 of the 63 x 63 frame), centred on the
player: the tile at view (3, 4) is the player's tile. One step moves the view by exactly one tile, so a
frame seen at position p can be pasted into a world canvas at p's pixel offset and cut out again later at
any other position, aligned to the pixel.

Each step the dream writes its newest frame at its position; before drawing the next frame it reads the
canvas at the next position: the remembered picture (3 channels, map rows only) plus a "seen" mask
(1 channel). Tiles that left the screen and come back are then in the remembered picture, which the
4-frame context cannot hold.

Write rule (`mode`):
  "newest"  every write overwrites (mem_v1). On a walk back, the dream's own recent (drifted) frames then
            overwrite the original view, so the memory mostly repeats what the context already holds.
  "keep"    the first view of each pixel is kept; only the tiles within NEAR tiles of the player are
            updated, which is where the world changes (chopping, placing, mining), so remembered terrain
            stays as first seen (the real context frames, in a dream) while the player's edits persist.

Everything is slicing and pasting (no learned parts), so the browser can do the same in JavaScript.
"""

from __future__ import annotations

import torch

TILE = 7
VIEW_ROWS, VIEW_COLS = 7, 9              # tiles in the map part of the view
MAP_H, MAP_W = VIEW_ROWS * TILE, VIEW_COLS * TILE   # 49 x 63 px (the HUD is below)
CENTER_ROW, CENTER_COL = 3, 4            # the player's tile within the view
WORLD = 64                               # Craftax-Classic map size in tiles
PAD = 6                                  # tiles of margin around the world, so views at the edge fit
CHANNELS = 4                             # remembered picture (3) + seen mask (1)


def view_origin(pos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Top-left canvas pixel (y, x) of the view centred on map position pos [B, 2] (row, col)."""
    pos = pos.long().clamp(0, WORLD - 1)
    return (pos[:, 0] - CENTER_ROW + PAD) * TILE, (pos[:, 1] - CENTER_COL + PAD) * TILE


class MapMemory:
    """One canvas per batch item. Frames are in the model's range [-1, 1], shape [B, 3, 63, 63].
    Reads and writes are batched gathers/scatters (no Python loop over the batch), so a dream of 256 players
    costs about the same as one."""

    SIZE = (WORLD + 2 * PAD) * TILE

    NEAR = 1                           # "keep" mode: tiles around the player that are always updated

    def __init__(self, batch: int, device, dtype=torch.float32, mode: str = "newest"):
        assert mode in ("newest", "keep")
        self.mode = mode
        self.canvas = torch.zeros(batch, self.SIZE, self.SIZE, 3, device=device, dtype=dtype)   # channels last
        self.seen = torch.zeros(batch, self.SIZE, self.SIZE, device=device, dtype=dtype)
        self.batch = batch
        dev = self.canvas.device
        self._ry = torch.arange(MAP_H, device=dev)
        self._rx = torch.arange(MAP_W, device=dev)
        n = self.NEAR
        near = torch.zeros(MAP_H, MAP_W, dtype=torch.bool, device=dev)
        near[(CENTER_ROW - n) * TILE:(CENTER_ROW + n + 1) * TILE, (CENTER_COL - n) * TILE:(CENTER_COL + n + 1) * TILE] = True
        self._near = near

    def _index(self, pos: torch.Tensor, rows: torch.Tensor):
        y, x = view_origin(pos.to(self.canvas.device))
        b = rows[:, None, None]
        return b, (y[rows, None] + self._ry)[:, :, None], (x[rows, None] + self._rx)[:, None, :]

    @torch.no_grad()
    def write(self, frames: torch.Tensor, pos: torch.Tensor, valid: torch.Tensor | None = None):
        """Paste the map rows of frames [B, 3, 63, 63] at positions pos [B, 2]; skip items where valid is False."""
        rows = torch.arange(self.batch, device=self.canvas.device)
        if valid is not None:
            rows = rows[torch.as_tensor(valid, device=self.canvas.device).bool()]
            if len(rows) == 0:
                return
        b, yy, xx = self._index(pos, rows)
        new = frames[rows.to(frames.device), :, :MAP_H].to(self.canvas.device, self.canvas.dtype).permute(0, 2, 3, 1)
        if self.mode == "keep":
            upd = (self.seen[b, yy, xx] < 0.5) | self._near
            new = torch.where(upd[..., None], new, self.canvas[b, yy, xx])
        self.canvas[b, yy, xx] = new
        self.seen[b, yy, xx] = 1.0

    @torch.no_grad()
    def read(self, pos: torch.Tensor) -> torch.Tensor:
        """The remembered view at positions pos [B, 2]: [B, 4, 63, 63] (picture, seen mask; HUD rows zero)."""
        rows = torch.arange(self.batch, device=self.canvas.device)
        b, yy, xx = self._index(pos, rows)
        out = torch.zeros(self.batch, CHANNELS, 63, 63, device=self.canvas.device, dtype=self.canvas.dtype)
        out[:, :3, :MAP_H] = self.canvas[b, yy, xx].permute(0, 3, 1, 2)
        out[:, 3, :MAP_H] = self.seen[b, yy, xx]
        return out


# movement classes predicted by the scoreboard's move head: the change of position from one frame to the next
MOVES = torch.tensor([[0, 0], [-1, 0], [1, 0], [0, -1], [0, 1]])   # none, row-1, row+1, col-1, col+1


def move_class(pos_now: torch.Tensor, pos_next: torch.Tensor) -> torch.Tensor:
    """Movement class (index into MOVES) of a position change [..., 2]; anything else (should not happen) -> 0."""
    d = (pos_next.long() - pos_now.long())
    m = MOVES.to(d.device)
    hit = (d[..., None, :] == m).all(-1)                  # [..., 5]
    cls = hit.float().argmax(-1)
    return torch.where(hit.any(-1), cls, torch.zeros_like(cls))


def apply_move(pos: torch.Tensor, cls: torch.Tensor) -> torch.Tensor:
    return (pos.long() + MOVES.to(pos.device)[cls]).clamp(0, WORLD - 1)
