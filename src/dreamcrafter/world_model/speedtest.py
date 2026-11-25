"""GPU speed test for dream training and bulk dreaming (run before the next long run).

Measures, per setting, training throughput in clips/s (batch x steps/s: the number that sets the cost of a run),
GPU utilization and memory (sampled from nvidia-smi while timing), the data loader on its own, and bulk dream
sampling speed in frames/s. Speed only: a bigger batch also changes the learning dynamics, so a winner still needs a
short quality check (same number of clips, compare one-step error) before a long run uses it.

    from dreamcrafter.world_model.speedtest import run_speed_test
    results = run_speed_test(cache_dir)
"""

from __future__ import annotations

import subprocess
import threading
import time
from types import SimpleNamespace

import numpy as np
import torch

from dreamcrafter.data.cache import ClipSampler
from dreamcrafter.world_model.model import DreamConfig, DreamDenoiser, sample_next
from dreamcrafter.world_model.scoreboard import Scoreboard
from dreamcrafter.world_model.train import batch_to_torch

TRAIN_SETTINGS = [  # (batch, compile, channels_last); the first is what dream_v1 uses
    (32, False, False), (64, False, False), (128, False, False),
    (32, False, True), (32, True, False), (128, True, True),
]
DREAM_SETTINGS = [(512, False), (1024, False), (512, True), (1024, True)]   # (batch, compile)


class GpuSampler:
    """Samples nvidia-smi utilization (%) and memory (MiB) in a background thread while a block runs."""

    def __init__(self, every_s: float = 0.5):
        self.every_s, self.util, self.mem, self._stop = every_s, [], [], threading.Event()

    def _loop(self):
        while not self._stop.is_set():
            try:
                out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
                                     capture_output=True, text=True, timeout=5).stdout.strip().splitlines()[0]
                u, m = (float(x) for x in out.split(","))
                self.util.append(u); self.mem.append(m)
            except Exception:
                pass
            self._stop.wait(self.every_s)

    def __enter__(self):
        self._t = threading.Thread(target=self._loop, daemon=True); self._t.start(); return self

    def __exit__(self, *a):
        self._stop.set(); self._t.join()

    def summary(self) -> dict:
        return {"gpu_util_mean": float(np.mean(self.util)) if self.util else None,
                "gpu_mem_max_mib": float(np.max(self.mem)) if self.mem else None}


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def time_loader(cache_dir, batch: int, length: int, n: int = 50, device: str = "cuda") -> float:
    """Clips/s the data loader alone can deliver (sampling + host->GPU copy)."""
    s = ClipSampler(cache_dir, length=length, batch=batch, seed=1)
    batch_to_torch(s.next(), device); _sync()
    t = time.time()
    for _ in range(n):
        batch_to_torch(s.next(), device)
    _sync()
    return n * batch / (time.time() - t)


def time_training(cache_dir, batch: int, compile_: bool, channels_last: bool, steps: int = 150, warmup: int = 30,
                  ar_steps: int = 4, dcfg: DreamConfig | None = None, device: str = "cuda") -> dict:
    """Clips/s of full training steps (denoiser + scoreboard, forward + backward + AdamW), bf16."""
    dcfg = dcfg or DreamConfig(residual=True, sigma_offset_noise=0.0)
    torch.manual_seed(0)
    den, sb = DreamDenoiser(dcfg).to(device), Scoreboard(min(dcfg.context, 4), dcfg.num_actions).to(device)
    if channels_last:
        den, sb = den.to(memory_format=torch.channels_last), sb.to(memory_format=torch.channels_last)
    loss_fn, sb_loss_fn = den.loss, sb.loss
    if compile_:
        loss_fn, sb_loss_fn = torch.compile(den.loss), torch.compile(sb.loss)
    opt = torch.optim.AdamW(list(den.parameters()) + list(sb.parameters()), lr=1e-4)
    sampler = ClipSampler(cache_dir, length=dcfg.context + ar_steps, batch=batch, seed=0)

    def step():
        frames, actions, states, rewards, dones = batch_to_torch(sampler.next(), device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=str(device).startswith("cuda")):
            loss, _ = loss_fn(frames, actions, states)
            sb_loss, _ = sb_loss_fn(frames, actions, states, rewards, dones)
        opt.zero_grad(set_to_none=True)
        (loss + sb_loss).backward()
        opt.step()

    t0 = time.time()
    for _ in range(warmup):          # includes compile time
        step()
    _sync(); warm_s = time.time() - t0
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    with GpuSampler() as g:
        t = time.time()
        for _ in range(steps):
            step()
        _sync(); dt = time.time() - t
    return {"batch": batch, "compile": compile_, "channels_last": channels_last, "steps_per_s": steps / dt,
            "clips_per_s": steps * batch / dt, "warmup_s": warm_s,
            "torch_peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0, **g.summary()}


@torch.no_grad()
def time_dreaming(batch: int, compile_: bool, steps: int = 3, n: int = 10, dcfg: DreamConfig | None = None,
                  device: str = "cuda") -> dict:
    """Bulk dream frames/s (next-frame sampling with `steps` denoising steps), bf16, untrained weights."""
    dcfg = dcfg or DreamConfig(residual=True, sigma_offset_noise=0.0)
    den = DreamDenoiser(dcfg).to(device).eval()
    if compile_:   # sample_next calls denoiser.denoise (not forward), so compile that method
        den = SimpleNamespace(cfg=den.cfg, denoise=torch.compile(den.denoise))
    K = dcfg.context
    obs = torch.rand(batch, 3 * K, 63, 63, device=device) * 2 - 1
    act = torch.zeros(batch, K, dtype=torch.long, device=device)
    st = torch.zeros(batch, 16, dtype=torch.long, device=device)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=str(device).startswith("cuda")):
        t0 = time.time()
        for _ in range(3):
            sample_next(den, obs, act, st, steps=steps)
        _sync(); warm_s = time.time() - t0
        with GpuSampler() as g:
            t = time.time()
            for _ in range(n):
                sample_next(den, obs, act, st, steps=steps)
            _sync(); dt = time.time() - t
    return {"batch": batch, "compile": compile_, "denoise_steps": steps, "frames_per_s": n * batch / dt,
            "warmup_s": warm_s, **g.summary()}


def run_speed_test(cache_dir, train_settings=TRAIN_SETTINGS, dream_settings=DREAM_SETTINGS, steps: int = 150,
                   log=lambda m: print(m, flush=True)) -> dict:
    res = {"gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu", "loader": {}, "train": [], "dream": []}
    for b in sorted({s[0] for s in train_settings}):
        res["loader"][b] = time_loader(cache_dir, b, length=8)
        log(f"loader batch {b}: {res['loader'][b]:,.0f} clips/s")
    base = None
    for b, c, cl in train_settings:
        try:
            r = time_training(cache_dir, b, c, cl, steps=steps)
        except Exception as e:   # e.g. out of memory or a compile failure: record it and go on
            r = {"batch": b, "compile": c, "channels_last": cl, "error": repr(e)[:300]}
            torch.cuda.empty_cache()
        base = base or r.get("clips_per_s")
        res["train"].append(r)
        if "error" in r:
            log(f"train batch {b} compile {c} channels_last {cl}: ERROR {r['error']}")
        else:
            log(f"train batch {b:3d} compile {c!s:5} channels_last {cl!s:5}: {r['clips_per_s']:6.0f} clips/s "
                f"({r['clips_per_s'] / base:.2f}x) | {r['steps_per_s']:.2f} steps/s | GPU util {r['gpu_util_mean']}% "
                f"| torch mem {r['torch_peak_mem_gb']:.1f} GB | warmup {r['warmup_s']:.0f}s")
    for b, c in dream_settings:
        try:
            r = time_dreaming(b, c)
        except Exception as e:
            r = {"batch": b, "compile": c, "error": repr(e)[:300]}
            torch.cuda.empty_cache()
        res["dream"].append(r)
        log(f"dream batch {b} compile {c}: " + (f"ERROR {r['error']}" if "error" in r else
                                                 f"{r['frames_per_s']:,.0f} frames/s | GPU util {r['gpu_util_mean']}%"))
    return res
