"""Scoreboard model: predicts the next HUD numbers (health, food, drink, energy, 12 inventory counts),
the reward and whether the game ends, from the last K frames, the current numbers and the action.

Step 6 adds a move head: how the player's position changes (none, row -1, row +1, col -1, col +1; see
memory.py), trained on the true positions. Summed up it gives the dream a position for the map memory.

The numbers are fed back as conditioning to the dream and used to draw the HUD (hud.py), so the
inventory stays exact and crisp, which matters for crafting chains (plan section 3.3, option 1).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from dreamcrafter.world_model.hud import N_SLOTS, N_VALUES


class Scoreboard(nn.Module):
    def __init__(self, context: int = 4, num_actions: int = 20, width: int = 64, hidden: int = 512):
        super().__init__()
        self.context = context
        c = width
        self.cnn = nn.Sequential(
            nn.Conv2d(3 * context, c, 3, padding=1), nn.GELU(),
            nn.Conv2d(c, c, 7, stride=7), nn.GELU(),                 # one vector per 7x7 tile -> 9x9
            nn.Conv2d(c, c, 3, padding=1), nn.GELU(),
            nn.Conv2d(c, c, 3, padding=1), nn.GELU(),
        )
        self.act_emb = nn.Embedding(num_actions, 64)
        self.state_emb = nn.Embedding(N_SLOTS * N_VALUES, 32)
        self.mlp = nn.Sequential(nn.Linear(c * 81 + 64 + N_SLOTS * 32, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU())
        self.delta_head = nn.Linear(hidden, N_SLOTS * N_VALUES)
        self.rew_head = nn.Linear(hidden, 1)
        self.end_head = nn.Linear(hidden, 1)
        self.move_head = nn.Linear(hidden, 5)
        self.register_buffer("slot_offset", torch.arange(N_SLOTS) * N_VALUES, persistent=False)

    def forward(self, obs, act, state):
        """obs [B, 3K, 63, 63] in [-1, 1]; act [B] long; state [B, 16] long -> dict of logits."""
        h = self.cnn(obs).flatten(1)
        s = self.state_emb(state.clamp(0, N_VALUES - 1) + self.slot_offset).flatten(1)
        z = self.mlp(torch.cat([h, self.act_emb(act), s], -1))
        return {"next_state": self.delta_head(z).view(-1, N_SLOTS, N_VALUES),
                "reward": self.rew_head(z).squeeze(-1), "end": self.end_head(z).squeeze(-1), "move": self.move_head(z)}

    def loss(self, frames, actions, states, rewards, dones, positions=None):
        """Same clip layout as DreamDenoiser.loss; trained on real frames (teacher forcing). With positions
        [B, L, 2], the move head is trained too."""
        K = self.context
        B, L = frames.shape[:2]
        tot, acc, macc = 0.0, [], []
        if positions is not None:
            from dreamcrafter.world_model.memory import move_class
            moves = move_class(positions[:, :-1], positions[:, 1:])          # [B, L-1]
        for i in range(L - K):
            obs = frames[:, i:i + K].reshape(B, 3 * K, *frames.shape[-2:])
            o = self(obs, actions[:, i + K - 1], states[:, i + K - 1])
            tgt = states[:, i + K]
            r, d = rewards[:, i + K - 1], dones[:, i + K - 1].float()
            ew = getattr(self, "event_weight", 1.0)           # > 1: achievement rewards and game-overs count more (rare)
            w = 1.0 + (ew - 1.0) * (r >= 0.5).float()
            tot = tot + F.cross_entropy(o["next_state"].reshape(-1, N_VALUES), tgt.reshape(-1).clamp(0, N_VALUES - 1)) \
                + (w * (o["reward"] - r) ** 2).mean() \
                + F.binary_cross_entropy_with_logits(o["end"], d, pos_weight=torch.as_tensor(float(ew), device=d.device))
            acc.append((o["next_state"].argmax(-1) == tgt).all(-1).float().mean())
            if positions is not None:
                m = moves[:, i + K - 1]
                tot = tot + F.cross_entropy(o["move"], m)
                macc.append((o["move"].argmax(-1) == m).float().mean())
        n = L - K
        logs = {"loss_scoreboard": float(tot.detach() / n), "scoreboard_exact": float(torch.stack(acc).mean())}
        if macc:
            logs["move_acc"] = float(torch.stack(macc).mean())
        return tot / n, logs

    @torch.no_grad()
    def predict(self, obs, act, state):
        o = self(obs, act, state)
        return o["next_state"].argmax(-1), o["reward"], torch.sigmoid(o["end"])

    @torch.no_grad()
    def predict_move(self, obs, act, state):
        """Movement class (index into memory.MOVES) from the last K frames, the action and the numbers."""
        return self(obs, act, state)["move"].argmax(-1)


def load_scoreboard(sb: Scoreboard, sd: dict, log=print):
    """Load saved scoreboard weights; weights saved before Step 6 have no move head, which then starts fresh."""
    missing, unexpected = sb.load_state_dict(sd, strict=False)
    assert not unexpected and set(missing) <= {"move_head.weight", "move_head.bias"}, (missing, unexpected)
    if missing:
        log("load: scoreboard has no move head yet; it starts untrained")
