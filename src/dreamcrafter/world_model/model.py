"""The dream: a DIAMOND-style diffusion world model for Craftax-Classic frames.

Adapted from DIAMOND (Alonso et al., NeurIPS 2024; MIT License, Copyright (c) 2024 Eloi Alonso),
https://github.com/eloialonso/diamond at commit 5bcd159. We reuse DIAMOND's network blocks
(models/blocks.py, loaded from the pinned checkout) and its EDM preconditioning and Euler sampler,
and add what the plan asks for:
  - conditioning on the scoreboard (16 HUD numbers) besides the last K frames and K actions,
  - 20 actions (17 game actions + 3 dream controls),
  - context-noise augmentation (noise the conditioning frames during training, with the noise
    level as an extra conditioning input; GameNGen-style, reduces drift),
  - a loss on the map rows only (the HUD is drawn from the scoreboard, see hud.py),
  - optional warm-start sampling (start from the last frame plus noise instead of pure noise).

Frames are 63x63 RGB in [-1, 1]; the U-Net pads to a multiple of 8 internally.
"""

from __future__ import annotations

import importlib.util
import math
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from dreamcrafter.world_model.hud import HUD_TOP, N_SLOTS, N_VALUES

DEFAULT_DIAMOND_SRC = os.environ.get("DIAMOND_SRC", "/content/third_party/diamond/src")
_BLOCKS = None


def diamond_blocks(src: str | None = None):
    """DIAMOND's models/blocks.py (pure PyTorch), loaded straight from the pinned checkout."""
    global _BLOCKS
    if _BLOCKS is None:
        path = Path(src or DEFAULT_DIAMOND_SRC) / "models" / "blocks.py"
        spec = importlib.util.spec_from_file_location("diamond_blocks", path)
        _BLOCKS = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_BLOCKS)
    return _BLOCKS


@dataclass
class DreamConfig:
    context: int = 4
    num_actions: int = 20
    cond_channels: int = 256
    depths: list = field(default_factory=lambda: [2, 2, 2, 2])
    channels: list = field(default_factory=lambda: [64, 64, 64, 64])
    attn_depths: list = field(default_factory=lambda: [0, 0, 0, 0])
    sigma_data: float = 0.5
    sigma_offset_noise: float = 0.3
    # training noise distribution (log-normal, as in DIAMOND)
    sigma_loc: float = -0.4
    sigma_scale: float = 1.2
    sigma_min_train: float = 2e-3
    sigma_max_train: float = 20.0
    # context-noise augmentation: per sample, conditioning frames get N(0, aug^2) with aug ~ U(0, max)
    ctx_aug_max: float = 0.3
    ctx_aug_prob: float = 0.8
    # residual: diffuse the change from the last context frame instead of the frame itself, so
    # "nothing changed" is the zero default and the network only has to learn what moves
    residual: bool = False
    # Step 6. memory: 4 extra input channels from the map memory (memory.py): the remembered view at the next
    # position + a seen mask, placed BEFORE the context frames in obs (so obs[:, -3:] is still the last frame).
    # act_context: how many of the latest actions condition the denoiser (0 = all `context` of them); lets a
    # long-context variant keep the 4-action conditioning of the model it starts from.
    memory: bool = False
    act_context: int = 0
    mem_mode: str = "newest"           # map memory write rule (memory.py): "newest" or "keep"

    @property
    def mem_channels(self) -> int:
        return 4 if self.memory else 0

    @property
    def n_act(self) -> int:
        return self.act_context or self.context


class InnerModel(nn.Module):
    def __init__(self, cfg: DreamConfig):
        super().__init__()
        b = diamond_blocks()
        c = cfg.cond_channels
        self.cfg = cfg
        self.noise_emb = b.FourierFeatures(c)
        self.aug_emb = b.FourierFeatures(c)
        self.act_emb = nn.Embedding(cfg.num_actions, c // cfg.n_act)
        self.state_emb = nn.Embedding(N_SLOTS * N_VALUES, c)
        self.cond_proj = nn.Sequential(nn.Linear(c, c), nn.SiLU(), nn.Linear(c, c))
        self.conv_in = b.Conv3x3(cfg.mem_channels + (cfg.context + 1) * 3, cfg.channels[0])
        self.unet = b.UNet(c, cfg.depths, cfg.channels, cfg.attn_depths)
        self.norm_out = b.GroupNorm(cfg.channels[0])
        self.conv_out = b.Conv3x3(cfg.channels[0], 3)
        nn.init.zeros_(self.conv_out.weight)
        self.register_buffer("slot_offset", torch.arange(N_SLOTS) * N_VALUES, persistent=False)

    def forward(self, noisy_next, c_noise, obs, act, state, aug):
        """noisy_next [B,3,H,W], c_noise [B], obs [B,(4 if memory)+3K,H,W], act [B,>=n_act] long (the latest
        n_act are used), state [B,16] long, aug [B]."""
        cond = (self.noise_emb(c_noise) + self.aug_emb(aug)
                + self.act_emb(act[:, -self.cfg.n_act:]).flatten(1)
                + self.state_emb(state.clamp(0, N_VALUES - 1) + self.slot_offset).mean(1))
        cond = self.cond_proj(cond)
        x = self.conv_in(torch.cat([obs, noisy_next], dim=1))
        x, _, _ = self.unet(x, cond)
        return self.conv_out(F.silu(self.norm_out(x)))


class DreamDenoiser(nn.Module):
    """EDM-preconditioned denoiser (DIAMOND formulation) with frame, action and scoreboard conditioning."""

    def __init__(self, cfg: DreamConfig | None = None):
        super().__init__()
        self.cfg = cfg or DreamConfig()
        self.inner = InnerModel(self.cfg)

    def conditioners(self, sigma):
        cfg = self.cfg
        sigma = (sigma ** 2 + cfg.sigma_offset_noise ** 2).sqrt()
        c_in = 1 / (sigma ** 2 + cfg.sigma_data ** 2).sqrt()
        c_skip = cfg.sigma_data ** 2 / (sigma ** 2 + cfg.sigma_data ** 2)
        c_out = sigma * c_skip.sqrt()
        c_noise = sigma.log() / 4
        e = lambda t: t.view(-1, 1, 1, 1)  # noqa: E731
        return e(c_in), e(c_out), e(c_skip), c_noise

    def model_output(self, noisy_next, sigma, obs, act, state, aug):
        c_in, c_out, c_skip, c_noise = self.conditioners(sigma)
        return self.inner(noisy_next * c_in, c_noise, obs / self.cfg.sigma_data, act, state, aug), (c_in, c_out, c_skip)

    @torch.no_grad()
    def denoise(self, noisy_next, sigma, obs, act, state, aug):
        out, (_, c_out, c_skip) = self.model_output(noisy_next, sigma, obs, act, state, aug)
        d = c_skip * noisy_next + c_out * out
        if self.cfg.residual:                              # a change: quantized once on the final frame
            return d.clamp(-2, 2)
        return quantize(d)                                 # quantize to 8 bit, as DIAMOND does

    def sample_sigma(self, n, device):
        cfg = self.cfg
        s = torch.randn(n, device=device) * cfg.sigma_scale + cfg.sigma_loc
        return s.exp().clip(cfg.sigma_min_train, cfg.sigma_max_train)

    def loss(self, frames, actions, states, backward=None, positions=None, prefix: int = 0):
        """frames [B, P+K+n, 3, H, W] in [-1, 1]; actions [B, P+K+n-1] long; states [B, P+K+n, 16] long.
        positions [B, P+K+n, 2] and prefix P (map memory only): the first P frames only go into the memory, as
        do the K context frames; each prediction is read against the memory at the true next position and then
        written into it.
        Predicts frames K .. K+n-1 autoregressively (each prediction is fed back as context, as in
        DIAMOND), with context-noise augmentation. Loss on map rows only. Returns (loss, logs).

        backward: optional callable run on each step's share of the loss right after that step. The fed-back
        predictions carry no gradient, so the steps are independent and the summed gradients are exactly those
        of the whole loss, but only one step's activations are kept at a time (8 steps per clip at batch 32 did
        not fit a 15 GB T4 otherwise). The returned loss is then detached."""
        cfg, K, P = self.cfg, self.cfg.context, prefix
        B, L = frames.shape[:2]
        n = L - P - K
        all_obs = frames.clone()
        mem = None
        if cfg.memory:
            from dreamcrafter.world_model.memory import MapMemory
            mem = MapMemory(B, frames.device, mode=cfg.mem_mode)
            for j in range(P + K):
                mem.write(frames[:, j], positions[:, j])
        mask = torch.zeros_like(frames[:, 0, :1])
        mask[..., :HUD_TOP, :] = 1.0
        total = 0.0
        for i in range(n):
            t = P + i + K                                   # index of the frame being predicted
            obs = all_obs[:, t - K:t].reshape(B, K * 3, *frames.shape[-2:])
            if mem is not None:
                obs = torch.cat([mem.read(positions[:, t]), obs], 1)
            aug = torch.rand(B, device=frames.device) * cfg.ctx_aug_max
            aug = torch.where(torch.rand(B, device=frames.device) < cfg.ctx_aug_prob, aug, torch.zeros_like(aug))
            obs = obs + aug.view(-1, 1, 1, 1) * torch.randn_like(obs)
            nxt = frames[:, t]
            base = all_obs[:, t - 1] if cfg.residual else torch.zeros_like(nxt)
            x0 = nxt - base
            act = actions[:, t - K:t]
            state = states[:, t - 1]
            sigma = self.sample_sigma(B, frames.device)
            offset = cfg.sigma_offset_noise * torch.randn(B, 3, 1, 1, device=frames.device)
            noisy = x0 + offset + torch.randn_like(nxt) * sigma.view(-1, 1, 1, 1)
            out, (c_in, c_out, c_skip) = self.model_output(noisy, sigma, obs, act, state, aug)
            target = (x0 - c_skip * noisy) / c_out
            step_loss = ((out - target) ** 2 * mask).sum() / (mask.sum() * 3)   # mean over map pixels
            if backward is not None:
                backward(step_loss / n)
                step_loss = step_loss.detach()
            total = total + step_loss
            with torch.no_grad():
                d = quantize(base + c_skip * noisy + c_out * out)
                d[..., HUD_TOP:, :] = nxt[..., HUD_TOP:, :]   # HUD comes from the scoreboard, not the dream
                all_obs[:, t] = d
                if mem is not None:
                    mem.write(d, positions[:, t])
        loss = total / n
        return loss, {"loss_denoise": float(loss.detach())}


def load_compatible(den: "DreamDenoiser", sd: dict, log=print):
    """Load a denoiser state dict saved with fewer input channels (no memory and/or a shorter context) into
    `den`: the old conv_in weights go to the LAST channels (latest frames + noisy frame), the new channels
    (memory, older frames) start at zero, so the model starts out computing exactly what the old one did."""
    own = den.state_dict()
    sd = dict(sd)
    for k in ("inner.conv_in.weight",):
        if k in sd and sd[k].shape != own[k].shape:
            old = sd[k]
            w = torch.zeros_like(own[k])
            w[:, -old.shape[1]:] = old
            sd[k] = w
            log(f"load: {k} {tuple(own[k].shape)} from {tuple(old.shape)}: new input channels start at zero")
    den.load_state_dict(sd)


def quantize(x):
    """Clamp to [-1, 1] and round to the 256 levels of an 8-bit image."""
    return ((x.clamp(-1, 1) + 1) * 127.5).round() / 127.5 - 1


def build_sigmas(num_steps: int, sigma_min: float = 2e-3, sigma_max: float = 5.0, rho: float = 7.0, device="cpu"):
    lin = torch.linspace(0, 1, num_steps, device=device)
    s = (sigma_max ** (1 / rho) + lin * (sigma_min ** (1 / rho) - sigma_max ** (1 / rho))) ** rho
    return torch.cat([s, s.new_zeros(1)])


@torch.no_grad()
def sample_next(denoiser: DreamDenoiser, obs, act, state, steps: int = 3, warm_start: float | None = None,
                aug_level: float = 0.0, last_frame=None, generator=None):
    """Euler sampler (DIAMOND). obs [B, 3K, H, W] in [-1, 1]. warm_start=sigma: start from the last
    context frame plus noise at that sigma instead of pure noise at sigma_max."""
    B, _, H, W = obs.shape
    dev = obs.device
    sigmas = build_sigmas(steps, sigma_max=warm_start or 5.0, device=dev)
    noise = torch.randn(B, 3, H, W, device=dev, generator=generator)
    residual = denoiser.cfg.residual
    base = obs[:, -3:] if residual else None             # the last context frame
    if residual:
        x = noise * sigmas[0]                              # warm start = "no change" plus noise
    else:
        x = (last_frame + noise * sigmas[0]) if (warm_start and last_frame is not None) else noise * sigmas[0]
    aug = torch.full((B,), aug_level, device=dev)
    for s, s_next in zip(sigmas[:-1], sigmas[1:]):
        sig = torch.full((B,), float(s), device=dev)
        den = denoiser.denoise(x, sig, obs, act, state, aug)
        x = x + (x - den) / s * (s_next - s)
    return quantize(base + x) if residual else x.clamp(-1, 1)


def config_dict(cfg: DreamConfig) -> dict:
    return asdict(cfg)
