"""Actor-critic network used in training and in the demo."""
import math

import torch
from torch import nn

from .symmetry import symmetrize


def _layer(n_in, n_out, std=math.sqrt(2)):
    layer = nn.Linear(n_in, n_out)
    nn.init.orthogonal_(layer.weight, std)
    nn.init.zeros_(layer.bias)
    return layer


def _mlp(n_in, hidden, n_out, out_std):
    layers, last = [], n_in
    for h in hidden:
        layers += [_layer(last, h), nn.Tanh()]
        last = h
    layers.append(_layer(last, n_out, out_std))
    return nn.Sequential(*layers)


class ActorCritic(nn.Module):
    """Actor: agent observation -> mean move (dx, dy); action noise = learned log_std.
    Critic: observation -> predicted sum of future rewards (for the PPO advantage)."""

    def __init__(self, obs_dim: int, hidden=(256, 256), log_std_init: float = -0.5, symmetric: bool = False):
        super().__init__()
        self.obs_dim, self.hidden = obs_dim, list(hidden)
        self.symmetric = symmetric  # act() averages the move over the 8 board rotations/reflections (app/ai/symmetry.py)
        self.actor = _mlp(obs_dim, hidden, 2, out_std=0.01)
        self.critic = _mlp(obs_dim, hidden, 1, out_std=1.0)
        self.log_std = nn.Parameter(torch.full((2,), float(log_std_init)))

    # .float(): with bf16 training (autocast) the probability math still runs in fp32
    def value(self, obs):
        return self.critic(obs).squeeze(-1).float()

    def dist(self, obs):
        return torch.distributions.Normal(self.actor(obs).float(), self.log_std.exp())

    @torch.no_grad()
    def act(self, obs, deterministic: bool = True):
        if self.symmetric:
            mean = symmetrize(self.actor, obs)
        else:
            mean = self.actor(obs)
        return mean if deterministic else mean + self.log_std.exp() * torch.randn_like(mean)

    # --- save / load (state_dict + sizes only; loading executes no code) ---

    def save(self, path):
        torch.save({"obs_dim": self.obs_dim, "hidden": self.hidden, "symmetric": self.symmetric,
                    "state_dict": self.state_dict()}, path)

    @classmethod
    def load(cls, path, device="cpu"):
        data = torch.load(path, map_location=device, weights_only=True)
        model = cls(data["obs_dim"], data["hidden"], symmetric=data.get("symmetric", False))
        model.load_state_dict(data["state_dict"])
        return model.to(device).eval()
