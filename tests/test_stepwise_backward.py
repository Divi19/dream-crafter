"""Backward after each dream step (DreamDenoiser.loss(backward=...)) gives the same gradients as one backward
on the summed loss: the fed-back predictions carry no gradient, so the steps are independent."""

import torch

from dreamcrafter.world_model.model import DreamConfig, DreamDenoiser


def grads(den, frames, actions, states, stepwise):
    den.zero_grad(set_to_none=True)
    torch.manual_seed(123)                          # same sigma / context-noise draws for both paths
    if stepwise:
        loss, _ = den.loss(frames, actions, states, backward=lambda l: l.backward())
        assert not loss.requires_grad
    else:
        loss, _ = den.loss(frames, actions, states)
        loss.backward()
    return float(loss), [p.grad.clone() for p in den.parameters() if p.grad is not None]


def test_stepwise_backward_matches_summed_loss():
    torch.manual_seed(0)
    d = DreamConfig(residual=True, sigma_offset_noise=0.0)
    den = DreamDenoiser(d)
    torch.nn.init.normal_(den.inner.conv_out.weight, std=0.05)   # non-zero output, so every layer gets gradient
    B, n = 2, 3
    frames = torch.rand(B, d.context + n, 3, 63, 63) * 2 - 1
    actions = torch.randint(0, 17, (B, d.context + n - 1))
    states = torch.randint(0, 10, (B, d.context + n, 16))
    l1, g1 = grads(den, frames, actions, states, stepwise=False)
    l2, g2 = grads(den, frames, actions, states, stepwise=True)
    assert abs(l1 - l2) < 1e-6 and len(g1) == len(g2) > 0
    for a, b in zip(g1, g2):
        assert torch.allclose(a, b, rtol=1e-4, atol=1e-6), (a - b).abs().max()
