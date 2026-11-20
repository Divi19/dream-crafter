"""Actor-critic MLP for symbolic Craftax-Classic observations.

Adapted from Craftax_Baselines (models/actor_critic.py, ActorCritic), MIT License,
Copyright (c) 2024 Michael Matthews. https://github.com/MichaelTMatthews/Craftax_Baselines
"""

from typing import Sequence

import distrax
import flax.linen as nn
import numpy as np
from flax.linen.initializers import constant, orthogonal


class ActorCritic(nn.Module):
    action_dim: int
    layer_width: int = 512
    activation: str = "tanh"

    @nn.compact
    def __call__(self, x):
        act = nn.relu if self.activation == "relu" else nn.tanh

        def mlp(h, out_dim, out_scale):
            for _ in range(3):
                h = act(nn.Dense(self.layer_width, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(h))
            return nn.Dense(out_dim, kernel_init=orthogonal(out_scale), bias_init=constant(0.0))(h)

        logits = mlp(x, self.action_dim, 0.01)
        value = mlp(x, 1, 1.0)
        return distrax.Categorical(logits=logits), value.squeeze(-1)
