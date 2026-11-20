"""Throughput benchmarks for the DIAMOND denoiser (PyTorch).

Uses DIAMOND's own Denoiser/InnerModel from a checkout of
github.com/eloialonso/diamond (pinned commit), with its Atari default sizes,
on synthetic 64x64 frames. Measures:
  - training steps/s (and frames/s) for a given batch size and number of
    autoregressive steps per sample (DIAMOND default 1; we plan longer rollouts),
  - sampling speed: frames/s for 3 Euler denoising steps at batch size 1
    (the interactive "play" setting).
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

NUM_ACTIONS = 17  # Craftax-Classic; dream-control actions get added later.
IMG_SIZE = 64  # 63x63 Craftax frame padded to 64x64.
NUM_COND = 4  # frames of context


def _import_diamond(diamond_src: str | Path):
    diamond_src = str(Path(diamond_src).resolve())
    if diamond_src not in sys.path:
        sys.path.insert(0, diamond_src)
    from models.diffusion import (  # type: ignore
        Denoiser,
        DenoiserConfig,
        DiffusionSampler,
        DiffusionSamplerConfig,
        InnerModelConfig,
        SigmaDistributionConfig,
    )
    from data import Batch  # type: ignore

    return locals()


def build_denoiser(diamond_src, device="cuda", channels=(64, 64, 64, 64)):
    d = _import_diamond(diamond_src)
    inner = d["InnerModelConfig"](
        img_channels=3,
        num_steps_conditioning=NUM_COND,
        cond_channels=256,
        depths=[2, 2, 2, 2],
        channels=list(channels),
        attn_depths=[0, 0, 0, 0],
        num_actions=NUM_ACTIONS,
    )
    denoiser = d["Denoiser"](
        d["DenoiserConfig"](inner_model=inner, sigma_data=0.5, sigma_offset_noise=0.3)
    ).to(device)
    denoiser.setup_training(
        d["SigmaDistributionConfig"](loc=-0.4, scale=1.2, sigma_min=2e-3, sigma_max=20)
    )
    return denoiser, d


def _sync(device):
    import torch

    if str(device).startswith("cuda"):
        torch.cuda.synchronize()


def _synthetic_batch(d, batch_size, seq_len, device):
    import torch

    return d["Batch"](
        obs=torch.rand(batch_size, seq_len, 3, IMG_SIZE, IMG_SIZE, device=device) * 2 - 1,
        act=torch.randint(0, NUM_ACTIONS, (batch_size, seq_len), device=device),
        rew=torch.zeros(batch_size, seq_len, device=device),
        end=torch.zeros(batch_size, seq_len, dtype=torch.long, device=device),
        trunc=torch.zeros(batch_size, seq_len, dtype=torch.long, device=device),
        mask_padding=torch.ones(batch_size, seq_len, dtype=torch.bool, device=device),
        info=[{}] * batch_size,
        segment_ids=[None] * batch_size,
    )


def train_steps_per_second(
    diamond_src,
    batch_size: int = 32,
    autoregressive_steps: int = 1,
    num_steps: int = 50,
    warmup: int = 5,
    amp: str | None = None,
    device: str = "cuda",
) -> dict:
    """amp: None (fp32), "bf16" (Ampere+, e.g. L4/A100) or "fp16" (with loss scaling, e.g. T4)."""
    import torch

    denoiser, d = build_denoiser(diamond_src, device)
    n_params = sum(p.numel() for p in denoiser.parameters())
    opt = torch.optim.AdamW(denoiser.parameters(), lr=1e-4, weight_decay=1e-2, eps=1e-8)
    batch = _synthetic_batch(d, batch_size, NUM_COND + autoregressive_steps, device)
    dtype = {None: None, "bf16": torch.bfloat16, "fp16": torch.float16}[amp]
    scaler = torch.amp.GradScaler(enabled=amp == "fp16")

    def step():
        opt.zero_grad(set_to_none=True)
        with torch.autocast(str(device).split(":")[0], dtype=dtype, enabled=amp is not None):
            loss, _ = denoiser(batch)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(denoiser.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()

    for _ in range(warmup):
        step()
    _sync(device)
    t0 = time.perf_counter()
    for _ in range(num_steps):
        step()
    _sync(device)
    dt = time.perf_counter() - t0

    sps = num_steps / dt
    return {
        "batch_size": batch_size,
        "autoregressive_steps": autoregressive_steps,
        "amp": amp or "fp32",
        "params_M": round(n_params / 1e6, 2),
        "train_steps_per_s": round(sps, 2),
        "predicted_frames_per_s": round(sps * batch_size * autoregressive_steps),
        "peak_mem_GB": round(torch.cuda.max_memory_allocated() / 1e9, 2) if str(device).startswith("cuda") else None,
    }


def sample_frames_per_second(
    diamond_src,
    num_denoising_steps: int = 3,
    batch_size: int = 1,
    num_frames: int = 100,
    device: str = "cuda",
) -> dict:
    import torch

    denoiser, d = build_denoiser(diamond_src, device)
    denoiser.eval()
    sampler = d["DiffusionSampler"](
        denoiser, d["DiffusionSamplerConfig"](num_steps_denoising=num_denoising_steps)
    )
    obs = torch.rand(batch_size, NUM_COND, 3, IMG_SIZE, IMG_SIZE, device=device) * 2 - 1
    act = torch.randint(0, NUM_ACTIONS, (batch_size, NUM_COND), device=device)

    for _ in range(5):
        sampler.sample(obs, act)
    _sync(device)
    t0 = time.perf_counter()
    for _ in range(num_frames):
        sampler.sample(obs, act)
    _sync(device)
    dt = time.perf_counter() - t0
    return {
        "denoising_steps": num_denoising_steps,
        "batch_size": batch_size,
        "frames_per_s": round(num_frames * batch_size / dt, 1),
    }
