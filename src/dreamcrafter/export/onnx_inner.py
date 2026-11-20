"""Export DIAMOND's inner denoiser network to ONNX.

Only the UNet ("inner model") goes to ONNX. The EDM pre/post-conditioning
(c_in, c_skip, c_out, noise schedule) is a few scalar ops we do in JavaScript,
which keeps the graph simple and lets the browser control the number of
denoising steps.

Inputs (batch 1, fixed shapes):
  noisy_next_obs float32 [1, 3, 64, 64]  (already scaled by c_in)
  c_noise        float32 [1]
  obs            float32 [1, 12, 64, 64] (4 context frames / sigma_data)
  act            int64   [1, 4]
Output:
  out            float32 [1, 3, 64, 64]
"""

from __future__ import annotations

from pathlib import Path


def export_inner_model(inner_model, path: str | Path, opset: int = 17) -> Path:
    import torch

    from dreamcrafter.bench.diamond_bench import IMG_SIZE, NUM_COND

    inner_model = inner_model.eval().cpu()
    dummy = (
        torch.randn(1, 3, IMG_SIZE, IMG_SIZE),
        torch.zeros(1),
        torch.randn(1, 3 * NUM_COND, IMG_SIZE, IMG_SIZE),
        torch.zeros(1, NUM_COND, dtype=torch.long),
    )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        inner_model,
        dummy,
        str(path),
        input_names=["noisy_next_obs", "c_noise", "obs", "act"],
        output_names=["out"],
        opset_version=opset,
        dynamo=False,
    )
    return path


def check_against_torch(inner_model, path: str | Path, atol: float = 1e-3) -> float:
    """Run the ONNX file with onnxruntime and return max abs diff vs PyTorch."""
    import numpy as np
    import onnxruntime as ort
    import torch

    from dreamcrafter.bench.diamond_bench import IMG_SIZE, NUM_COND

    inner_model = inner_model.eval().cpu()
    g = torch.Generator().manual_seed(0)
    x = torch.randn(1, 3, IMG_SIZE, IMG_SIZE, generator=g)
    c = torch.tensor([0.3])
    o = torch.randn(1, 3 * NUM_COND, IMG_SIZE, IMG_SIZE, generator=g)
    a = torch.randint(0, 17, (1, NUM_COND), generator=g)
    with torch.no_grad():
        ref = inner_model(x, c, o, a).numpy()
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    got = sess.run(None, {"noisy_next_obs": x.numpy(), "c_noise": c.numpy(), "obs": o.numpy(), "act": a.numpy()})[0]
    diff = float(np.abs(ref - got).max())
    assert diff < atol, f"ONNX mismatch: {diff}"
    return diff


def make_fused_sampler(denoiser, num_steps: int = 3, sigma_min: float = 2e-3, sigma_max: float = 5.0, rho: int = 7):
    """Wrap a DIAMOND Denoiser so one forward pass = one full dream frame.

    Inputs:  obs [1, 12, 64, 64] in [-1, 1] (4 context frames), act int64 [1, 4],
             noise [1, 3, 64, 64] standard normal (drawn in JS).
    Output:  next frame [1, 3, 64, 64] in [-1, 1].
    Euler sampler with DIAMOND's EDM preconditioning, unrolled num_steps times.
    """
    import torch
    from torch import nn

    min_inv, max_inv = sigma_min ** (1 / rho), sigma_max ** (1 / rho)
    lin = torch.linspace(0, 1, num_steps)
    sigmas = [float(s) for s in (max_inv + lin * (min_inv - max_inv)) ** rho] + [0.0]
    sd, so = denoiser.cfg.sigma_data, denoiser.cfg.sigma_offset_noise

    class FusedSampler(nn.Module):
        def __init__(self):
            super().__init__()
            self.inner = denoiser.inner_model

        def forward(self, obs, act, noise):
            x = noise * sigmas[0]
            rescaled_obs = obs / sd
            for s, s_next in zip(sigmas[:-1], sigmas[1:]):
                se = (s**2 + so**2) ** 0.5
                c_in = 1 / (se**2 + sd**2) ** 0.5
                c_skip = sd**2 / (se**2 + sd**2)
                c_out = se * c_skip**0.5
                c_noise = torch.full((1,), float(torch.log(torch.tensor(se)) / 4))
                out = self.inner(x * c_in, c_noise, rescaled_obs, act)
                denoised = (c_skip * x + c_out * out).clamp(-1, 1)
                denoised = torch.round((denoised + 1) * 127.5) / 127.5 - 1
                x = x + (x - denoised) / s * (s_next - s)
            return x

    return FusedSampler().eval()


def export_fused_sampler(denoiser, path: str | Path, num_steps: int = 3, opset: int = 17) -> Path:
    import torch

    from dreamcrafter.bench.diamond_bench import IMG_SIZE, NUM_COND

    model = make_fused_sampler(denoiser.cpu(), num_steps)
    dummy = (
        torch.rand(1, 3 * NUM_COND, IMG_SIZE, IMG_SIZE) * 2 - 1,
        torch.zeros(1, NUM_COND, dtype=torch.long),
        torch.randn(1, 3, IMG_SIZE, IMG_SIZE),
    )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(model, dummy, str(path), input_names=["obs", "act", "noise"],
                      output_names=["next_obs"], opset_version=opset, dynamo=False)
    return path
