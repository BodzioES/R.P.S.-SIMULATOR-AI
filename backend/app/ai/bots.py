"""Bot heurystyczny: punkt odniesienia i przeciwnik w treningu.

Dwie zasady: gon najblizsza ofiare, a gdy drapieznik jest blizej niz `flee_dist`, uciekaj
od niego. Korzysta z tej samej obserwacji co siec (radar do ofiary i drapieznika), wiec nie
ma zadnej przewagi informacyjnej. Model jest "dobry", gdy bije tego bota (K/D > 1).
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
        chase = prey / (prey.norm(dim=-1, keepdim=True) + 1e-9)  # gdy brak ofiary: wektor 0
        flee = -pred / (pred.norm(dim=-1, keepdim=True) + 1e-9)
        danger = (pred.norm(dim=-1) * self.board < self.flee_dist) & (obs[..., p + 5] > 0)
        return torch.where(danger[..., None], flee, chase)
