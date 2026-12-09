"""Ewaluacja polityk (wszystkie gry naraz, na CPU albo GPU).

Miara: K/D (przejecia / straty) agentow sterowanych modelem, gdy jedna frakcja gra modelem,
a dwie pozostale przeciwnikiem. Liczymy ja przeciw dwom przeciwnikom:
  - losowym:  latwy przeciwnik, dobry model powinien go wyraznie wykorzystywac,
  - botowi heurystycznemu ("gon ofiare, uciekaj przed bliskim drapieznikiem"): kompetentny
    przeciwnik. K/D > 1 oznacza, ze model gra lepiej niz ta prosta strategia.
Wynik laczny (score, combined_score) = K/D vs bot, karany gdy K/D vs losowi < 2 albo gdy w self-play
konczy sie < 90% gier, albo gdy agenci siedza w katach; po nim wybierany jest best_model.
Gracz identyczny z przeciwnikiem ma K/D ~ 1.0 (gra jest symetryczna).

Uwaga: koncowy udzial frakcji NIE jest dobra miara umiejetnosci. W RPS frakcja, ktora
za szybko wytepi swoja ofiare, zostaje bez nikogo, kto trzymalby w szachu jej drapieznika,
i zwykle przegrywa cala gre (paradoks RPS). Udzial jest logowany tylko informacyjnie.
"""

import torch

from ..config import EnvConfig, RewardConfig
from ..env.core import RPSBatch
from .bots import HeuristicPolicy
from .policies import RandomPolicy

CORNER_DIST = 2.0  # agent jest 'w kacie', gdy jest blizej niz tyle od dwoch scian naraz


@torch.no_grad()
def play(act, opponent_act, env_cfg: EnvConfig, reward_cfg: RewardConfig, model_faction, device="cpu", seed=0):
    """Rozgrywa G = len(model_faction) gier naraz, kazda do pierwszego konca.

    model_faction (G,): ktora frakcja w grze g gra modelem (-1 = wszystkie, self-play).
    Pozostale frakcje gra opponent_act. Zwraca slownik tensorow per gra.
    """
    model_faction = torch.as_tensor(model_faction, device=device)
    G, N = len(model_faction), env_cfg.num_agents
    env = RPSBatch(env_cfg, reward_cfg, n_games=G, device=device, seed=seed)
    active = torch.ones(G, dtype=torch.bool, device=device)
    kills = torch.zeros(G, 2, device=device)   # [model, przeciwnik]
    deaths = torch.zeros(G, 2, device=device)
    length = torch.zeros(G, dtype=torch.long, device=device)
    winner = torch.full((G,), -1, dtype=torch.long, device=device)
    final = torch.zeros(G, 3, dtype=torch.long, device=device)
    conversions = torch.zeros(G, dtype=torch.long, device=device)
    corner_steps = torch.zeros(G, device=device)  # kroki agentow modelu spedzone w kacie
    model_steps = torch.zeros(G, device=device)

    max_steps = env_cfg.episode_length if env_cfg.episode_length > 0 else 1000
    for _ in range(max_steps):  # stala liczba krokow -> zero synchronizacji z GPU w petli
        obs = env.observe()
        is_model = (model_faction[:, None] < 0) | (env.types == model_faction[:, None])  # (G, N)
        flat = obs.reshape(G * N, -1)
        own = act(flat).reshape(G, N, 2)
        other = own if opponent_act is act else opponent_act(flat).reshape(G, N, 2)  # self-play: raz
        actions = torch.where(is_model[..., None], own, other)
        _, term, trunc, info = env.step(actions)
        a = active[:, None]
        in_corner = (torch.minimum(env.pos - env.lo, env.hi - env.pos) < CORNER_DIST).all(dim=-1)  # (G, N)
        corner_steps += (in_corner & is_model & a).sum(dim=1)
        model_steps += (is_model & a).sum(dim=1)
        for col, who in ((0, is_model), (1, ~is_model)):
            kills[:, col] += (info["captures"] * (who & a)).sum(dim=1)
            deaths[:, col] += (info["converted"] & who & a).sum(dim=1)
        ended = active & (term | trunc)
        length = torch.where(ended, env.steps, length)
        winner = torch.where(ended, info["winner"], winner)
        final = torch.where(ended[:, None], info["populations"], final)
        conversions = torch.where(ended, env.total_conversions, conversions)
        active &= ~ended
    return {"kills": kills, "deaths": deaths, "length": length, "winner": winner,
            "final": final, "conversions": conversions, "model_faction": model_faction,
            "corner_steps": corner_steps, "model_steps": model_steps}


def evaluate_vs(act, opponent_act, env_cfg, reward_cfg, games_per_type=64, device="cpu", seed=10_000):
    faction = torch.arange(3 * games_per_type, device=device) % 3
    res = play(act, opponent_act, env_cfg, reward_cfg, faction, device, seed)
    k, d = res["kills"].sum(dim=0), res["deaths"].sum(dim=0)
    share = res["final"].gather(1, faction[:, None]).squeeze(1).float() / env_cfg.num_agents
    return {
        "kd": float(k[0] / d[0].clamp(min=1)),
        "kd_opponent": float(k[1] / d[1].clamp(min=1)),
        "kills_per_game": float(k[0] / len(faction)),
        "share": float(share.mean()),
        "win_rate": float((res["winner"] == faction).float().mean()),
    }


def evaluate_vs_random(act, env_cfg, reward_cfg, games_per_type=64, device="cpu", seed=10_000):
    return evaluate_vs(act, RandomPolicy(seed).act, env_cfg, reward_cfg, games_per_type, device, seed)


def evaluate_vs_heuristic(act, env_cfg, reward_cfg, games_per_type=64, device="cpu", seed=30_000):
    bot = HeuristicPolicy(env_cfg).act
    return evaluate_vs(act, bot, env_cfg, reward_cfg, games_per_type, device, seed)


RANDOM_KD_FLOOR = 2.0   # ponizej tego K/D vs losowi model jest karany proporcjonalnie
DECISIVE_TARGET = 0.9   # ponizej tego odsetka rozstrzygnietych gier w self-play model jest karany
CORNER_MAX = 0.2        # powyzej tego udzialu czasu w kacie (self-play) model jest karany; bot: ~0.14


def combined_score(kd_random: float, kd_heuristic: float, decisive_rate: float = 1.0,
                   corner_share: float = 0.0) -> float:
    """Wynik do wyboru best_model: liczy sie K/D vs bot.

    K/D vs losowi jest tylko progiem (RANDOM_KD_FLOOR) - powyzej niego nie daje
    nic wiecej, wiec model nie moze "nadrobic" slabej gry z botem bijac losowych.
    decisive_rate (self-play) tez jest progiem: rps-evo-1 mial K/D vs bot ~4, ale gral tak
    defensywnie, ze miedzy soba gry konczyly sie tylko w 20% (frakcje krazyly w nieskonczonosc).
    corner_share (self-play): rps-evo-2 spedzal 51% czasu w katach (bot 14%) i 91% gier konczyl
    w tej samej cwiartce planszy. Powyzej CORNER_MAX wynik maleje proporcjonalnie (CORNER_MAX / udzial).
    """
    kd_r, kd_h = max(kd_random, 0.0), max(kd_heuristic, 0.0)
    return (kd_h * min(1.0, kd_r / RANDOM_KD_FLOOR) * min(1.0, max(decisive_rate, 0.0) / DECISIVE_TARGET)
            * min(1.0, CORNER_MAX / max(corner_share, 1e-9)))


def evaluate_self_play(act, env_cfg, reward_cfg, n_games=64, device="cpu", seed=20_000):
    res = play(act, act, env_cfg, reward_cfg, torch.full((n_games,), -1), device, seed)
    return {
        "decisive_rate": float((res["winner"] >= 0).float().mean()),
        "mean_length": float(res["length"].float().mean()),
        "conversions": float(res["conversions"].float().mean()),
        "corner_share": float(res["corner_steps"].sum() / res["model_steps"].sum().clamp(min=1)),
    }
