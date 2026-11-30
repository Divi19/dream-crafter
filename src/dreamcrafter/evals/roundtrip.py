"""Round-trip memory metrics (C5): walk out N steps and back, then compare the dream's returning view with the real one
(map rows only, the HUD is drawn from numbers) with the standard image metrics used by recent world-model memory papers
(Long-Context State-Space Video World Models 2025; Spatial Memory Intelligence 2026): PSNR, SSIM and LPIPS, plus our
referee's static-tile accuracy (evals.suite). Same cases as the Step 3/6 out-and-back test (32 per walk length)."""

from __future__ import annotations

import numpy as np
import torch

from dreamcrafter.world_model.hud import HUD_TOP


def psnr(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """uint8 images [N, H, W, 3] -> per-image PSNR in dB."""
    mse = ((a.astype(np.float64) - b.astype(np.float64)) ** 2).mean((1, 2, 3))
    return 10 * np.log10(255.0 ** 2 / np.maximum(mse, 1e-10))


def ssim(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    from skimage.metrics import structural_similarity
    return np.array([structural_similarity(x, y, channel_axis=-1, data_range=255) for x, y in zip(a, b)])


def lpips_dist(a: np.ndarray, b: np.ndarray, device="cuda") -> np.ndarray:
    import lpips
    net = lpips.LPIPS(net="alex", verbose=False).to(device)
    t = lambda x: torch.as_tensor(x, device=device).permute(0, 3, 1, 2).float() / 127.5 - 1   # noqa: E731
    with torch.no_grad():
        return net(t(a), t(b)).flatten().cpu().numpy()


def roundtrip_metrics(dream_ret: np.ndarray, real_ret: np.ndarray, distances: np.ndarray, device="cuda") -> dict:
    """dream_ret, real_ret uint8 [N, 63, 63, 3] at the return frame; distances [N]."""
    d, r = dream_ret[:, :HUD_TOP], real_ret[:, :HUD_TOP]
    m = {"psnr": psnr(d, r), "ssim": ssim(d, r), "lpips": lpips_dist(d, r, device)}
    out = {k: float(v.mean()) for k, v in m.items()}
    out["by_distance"] = {int(n): {k: float(v[distances == n].mean()) for k, v in m.items()} for n in np.unique(distances)}
    return out
