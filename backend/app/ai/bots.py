"""Heuristic bot: the reference point and a training opponent.

Two rules: chase the nearest prey, and flee from the predator when it is closer than
`flee_dist`. It reads the same observation as the network (radar to prey and predator), so it has
no information advantage. A model is "good" when it beats this bot (K/D > 1).
"""
import torch

from ..config import EnvConfig


class HeuristicPolicy:
    def __init__(self, env_cfg: EnvConfig, flee_dist: float = 3.0):
        self.p = env_cfg.radar_offset
        self.board = env_cfg.board_size
        self.flee_dist = flee_dist

    def act(self, obs):
        p = self.p
        prey, pred = obs[..., p:p + 2], obs[..., p + 3:p + 5]
        chase = prey / (prey.norm(dim=-1, keepdim=True) + 1e-9)  # no prey: zero vector
        flee = -pred / (pred.norm(dim=-1, keepdim=True) + 1e-9)
        danger = (pred.norm(dim=-1) * self.board < self.flee_dist) & (obs[..., p + 5] > 0)
        return torch.where(danger[..., None], flee, chase)
