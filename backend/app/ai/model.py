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


def add_persona(obs, persona):
    """obs (..., D) with consecutive blocks of N rows = agents 0..N-1 of one game; persona (N, p).
    Returns (..., D + p): every agent's observation followed by its persona vector."""
    N, p = persona.shape
    lead, D = obs.shape[:-1], obs.shape[-1]
    x = obs.reshape(-1, N, D)
    x = torch.cat([x, persona.to(x.dtype).expand(x.shape[0], N, p)], dim=-1)
    return x.reshape(*lead, D + p)


class ActorCritic(nn.Module):
    """Actor: agent observation -> mean move (dx, dy); action noise = learned log_std.
    Critic: observation -> predicted sum of future rewards (for the PPO advantage).

    Persona (persona_dim > 0): every agent index 0..N-1 has its own fixed vector of persona_dim
    numbers, appended to its observation before the actor. The network stays shared, but agents in
    the same situation can now act differently (one flanks, another goes straight), so allies no
    longer collapse into one ball. Evolution mutates the persona vectors together with the weights.
    The first number is the "handedness": it flips sign under mirror reflections of the board
    (app/ai/symmetry.py), so a symmetric policy can still have left- and right-flankers.
    The persona belongs to the agent index, not to the faction: a converted agent keeps it.
    act()/dist() therefore expect observations in blocks of N rows (agents 0..N-1 of one game).
    """

    def __init__(self, obs_dim: int, hidden=(256, 256), log_std_init: float = -0.5, symmetric: bool = False,
                 persona_dim: int = 0, num_agents: int = 0):
        super().__init__()
        self.obs_dim, self.hidden = obs_dim, list(hidden)
        self.symmetric = symmetric  # act() averages the move over the 8 board rotations/reflections (app/ai/symmetry.py)
        self.persona_dim, self.num_agents = persona_dim, num_agents
        self.actor = _mlp(obs_dim + persona_dim, hidden, 2, out_std=0.01)
        self.critic = _mlp(obs_dim, hidden, 1, out_std=1.0)
        self.log_std = nn.Parameter(torch.full((2,), float(log_std_init)))
        if persona_dim:
            assert num_agents > 0, "a persona needs num_agents"
            self.persona = nn.Parameter(torch.randn(num_agents, persona_dim))

    def actor_input(self, obs):
        return add_persona(obs, self.persona) if self.persona_dim else obs

    # .float(): with bf16 training (autocast) the probability math still runs in fp32
    def value(self, obs):
        return self.critic(obs).squeeze(-1).float()

    def dist(self, obs):
        return torch.distributions.Normal(self.actor(self.actor_input(obs)).float(), self.log_std.exp())

    @torch.no_grad()
    def act(self, obs, deterministic: bool = True):
        x = self.actor_input(obs)
        if self.symmetric:
            mean = symmetrize(self.actor, x, self.persona_dim)
        else:
            mean = self.actor(x)
        return mean if deterministic else mean + self.log_std.exp() * torch.randn_like(mean)

    @torch.no_grad()
    def with_persona(self, persona_dim: int, num_agents: int, seed: int = 0) -> "ActorCritic":
        """A copy with a persona added. The weights of the new inputs are zero, so the copy plays
        exactly like this model until evolution starts using the persona."""
        assert self.persona_dim == 0, "the model already has a persona"
        new = ActorCritic(self.obs_dim, self.hidden, symmetric=self.symmetric, persona_dim=persona_dim,
                          num_agents=num_agents).to(self.log_std.device)
        state = self.state_dict()
        w = state["actor.0.weight"]
        state["actor.0.weight"] = torch.cat([w, w.new_zeros(w.shape[0], persona_dim)], dim=1)
        gen = torch.Generator().manual_seed(seed)
        state["persona"] = torch.randn(num_agents, persona_dim, generator=gen).to(w.device)
        new.load_state_dict(state)
        return new

    # --- save / load (state_dict + sizes only; loading executes no code) ---

    def save(self, path):
        torch.save({"obs_dim": self.obs_dim, "hidden": self.hidden, "symmetric": self.symmetric,
                    "persona_dim": self.persona_dim, "num_agents": self.num_agents,
                    "state_dict": self.state_dict()}, path)

    @classmethod
    def load(cls, path, device="cpu"):
        data = torch.load(path, map_location=device, weights_only=True)
        model = cls(data["obs_dim"], data["hidden"], symmetric=data.get("symmetric", False),
                    persona_dim=data.get("persona_dim", 0), num_agents=data.get("num_agents", 0))
        model.load_state_dict(data["state_dict"])
        return model.to(device).eval()
