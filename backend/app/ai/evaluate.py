"""Ewaluacja polityk (wszystkie gry naraz, na CPU albo GPU).

Glowna miara: K/D (przejecia / straty) agentow sterowanych modelem, gdy jedna frakcja
gra modelem, a dwie pozostale losowo. Losowy gracz ma K/D ~ 1.0 (gra jest symetryczna),
wiec wszystko powyzej 1.0 to realna umiejetnosc: model lapie ofiary i ucieka drapieznikom.

Uwaga: koncowy udzial frakcji NIE jest dobra miara umiejetnosci. W RPS frakcja, ktora
za szybko wytepi swoja ofiare, zostaje bez nikogo, kto trzymalby w szachu jej drapieznika,
i zwykle przegrywa cala gre (paradoks RPS). Udzial jest logowany tylko informacyjnie.
"""
import torch

from ..config import EnvConfig, RewardConfig
from ..env.core import RPSBatch
from .policies import RandomPolicy


@torch.no_grad()
def play(act, env_cfg: EnvConfig, reward_cfg: RewardConfig, model_faction, device="cpu", seed=0):
    """Rozgrywa G = len(model_faction) gier naraz, kazda do pierwszego konca.

    model_faction (G,): ktora frakcja w grze g gra modelem (-1 = wszystkie, self-play).
    Pozostale frakcje graja losowo. Zwraca slownik tensorow per gra.
    """
    model_faction = torch.as_tensor(model_faction, device=device)
    G, N = len(model_faction), env_cfg.num_agents
    env = RPSBatch(env_cfg, reward_cfg, n_games=G, device=device, seed=seed)
    rnd = RandomPolicy(seed)
    active = torch.ones(G, dtype=torch.bool, device=device)
    kills = torch.zeros(G, 2, device=device)   # [model, losowi]
    deaths = torch.zeros(G, 2, device=device)
    length = torch.zeros(G, dtype=torch.long, device=device)
    winner = torch.full((G,), -1, dtype=torch.long, device=device)
    final = torch.zeros(G, 3, dtype=torch.long, device=device)
    conversions = torch.zeros(G, dtype=torch.long, device=device)

    max_steps = env_cfg.episode_length if env_cfg.episode_length > 0 else 1000
    for _ in range(max_steps):  # stala liczba krokow -> zero synchronizacji z GPU w petli
        obs = env.observe()
        is_model = (model_faction[:, None] < 0) | (env.types == model_faction[:, None])  # (G, N)
        actions = torch.where(is_model[..., None], act(obs.reshape(G * N, -1)).reshape(G, N, 2), rnd.act(obs))
        _, term, trunc, info = env.step(actions)
        a = active[:, None]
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
            "final": final, "conversions": conversions, "model_faction": model_faction}


def evaluate_vs_random(act, env_cfg, reward_cfg, games_per_type=64, device="cpu", seed=10_000):
    faction = torch.arange(3 * games_per_type, device=device) % 3
    res = play(act, env_cfg, reward_cfg, faction, device, seed)
    k, d = res["kills"].sum(dim=0), res["deaths"].sum(dim=0)
    share = res["final"].gather(1, faction[:, None]).squeeze(1).float() / env_cfg.num_agents
    return {
        "kd": float(k[0] / d[0].clamp(min=1)),
        "kd_random": float(k[1] / d[1].clamp(min=1)),
        "kills_per_game": float(k[0] / len(faction)),
        "share": float(share.mean()),
        "win_rate": float((res["winner"] == faction).float().mean()),
    }


def evaluate_self_play(act, env_cfg, reward_cfg, n_games=64, device="cpu", seed=20_000):
    res = play(act, env_cfg, reward_cfg, torch.full((n_games,), -1), device, seed)
    return {
        "decisive_rate": float((res["winner"] >= 0).float().mean()),
        "mean_length": float(res["length"].float().mean()),
        "conversions": float(res["conversions"].float().mean()),
    }
