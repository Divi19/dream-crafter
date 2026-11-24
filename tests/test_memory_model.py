"""Step 6 wiring, on CPU with small random models: a memory (or longer-context) denoiser loaded from
weights without those inputs computes exactly what the old model did, its training loss runs with a
prefix and positions, and the dream rolls out with the map memory and a running position."""

import numpy as np
import torch

from dreamcrafter.world_model.dream import DreamModel
from dreamcrafter.world_model.model import DreamConfig, DreamDenoiser, load_compatible
from dreamcrafter.world_model.scoreboard import Scoreboard, load_scoreboard

SMALL = dict(residual=True, sigma_offset_noise=0.0, channels=[16, 16, 16, 16], cond_channels=64)


def _old_and_new(**new):
    torch.manual_seed(0)
    old = DreamDenoiser(DreamConfig(**SMALL)).eval()
    torch.nn.init.normal_(old.inner.conv_out.weight, std=0.05)
    nd = DreamDenoiser(DreamConfig(**SMALL, **new)).eval()
    load_compatible(nd, old.state_dict(), log=lambda m: None)
    return old, nd


def _inputs(K, extra=0, seed=1):
    g = torch.Generator().manual_seed(seed)
    obs = torch.rand(2, extra + 3 * K, 63, 63, generator=g) * 2 - 1
    return (torch.randn(2, 3, 63, 63, generator=g), torch.full((2,), 0.7), obs,
            torch.randint(0, 17, (2, K), generator=g), torch.randint(0, 10, (2, 16), generator=g), torch.zeros(2))


def test_memory_model_starts_as_the_old_model():
    old, nd = _old_and_new(memory=True)
    noisy, sigma, obs, act, state, aug = _inputs(4)
    mem = torch.rand(2, 4, 63, 63) * 2 - 1                      # anything: its weights start at zero
    a = old.denoise(noisy, sigma, obs, act, state, aug)
    b = nd.denoise(noisy, sigma, torch.cat([mem, obs], 1), act, state, aug)
    assert torch.allclose(a, b, atol=1e-5)


def test_long_context_model_starts_as_the_old_model():
    old, nd = _old_and_new(context=16, act_context=4)
    noisy, sigma, obs, act, state, aug = _inputs(4)
    older = torch.rand(2, 36, 63, 63) * 2 - 1
    a = old.denoise(noisy, sigma, obs, act, state, aug)
    b = nd.denoise(noisy, sigma, torch.cat([older, obs], 1), act, state, aug)
    assert torch.allclose(a, b, atol=1e-5)


def test_memory_loss_and_dream_run():
    torch.manual_seed(0)
    den = DreamDenoiser(DreamConfig(**SMALL, memory=True))
    torch.nn.init.normal_(den.inner.conv_out.weight, std=0.05)    # a fresh model's output conv is zero
    sb = Scoreboard(4, 20)
    P, K, n, B = 6, 4, 3, 2
    L = P + K + n
    frames = torch.rand(B, L, 3, 63, 63) * 2 - 1
    actions = torch.randint(1, 5, (B, L - 1))
    states = torch.randint(0, 10, (B, L, 16))
    pos = 32 + torch.cumsum(torch.randint(-1, 2, (B, L, 2)) * (torch.rand(B, L, 1) < 0.5), 1)
    loss, _ = den.loss(frames, actions, states, positions=pos, prefix=P)
    loss.backward()
    assert den.inner.conv_in.weight.grad[:, :4].abs().sum() > 0      # the memory channels get gradient
    sl, logs = sb.loss(frames[:, P:], actions[:, P:], states[:, P:], torch.zeros(B, L - P - 1),
                       torch.zeros(B, L - P - 1, dtype=torch.bool), positions=pos[:, P:])
    assert "move_acc" in logs
    dm = DreamModel(den.eval(), sb.eval(), device="cpu")
    ctx = np.random.randint(0, 256, (B, K, 63, 63, 3), dtype=np.uint8)
    f, s = dm.dream(ctx, np.zeros((B, 16), int), np.random.randint(0, 17, (B, K - 1 + 5)),
                    ctx_pos=np.full((B, K, 2), 30))
    assert f.shape == (B, 5, 63, 63, 3) and s.shape == (B, 5, 16)


def test_old_scoreboard_weights_load_without_a_move_head():
    sb = Scoreboard(4, 20)
    sd = {k: v for k, v in sb.state_dict().items() if not k.startswith("move_head")}
    load_scoreboard(Scoreboard(4, 20), sd, log=lambda m: None)
