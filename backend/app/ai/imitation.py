"""Start od naśladowania bota (imitation learning / behavior cloning).

Zanim ruszy PPO, aktor przez kilka tysięcy kroków uczy się zwykłym uczeniem nadzorowanym
odtwarzać ruchy bota heurystycznego: obserwacja -> ruch bota (strata MSE). Dzięki temu PPO nie
musi wymyślać strategii od zera, tylko ulepsza już rozsądną.

Problem samego kopiowania: siec widzi tylko sytuacje, w ktore wpada bot, a jej wlasne drobne
bledy prowadza do sytuacji, ktorych nigdy nie widziala. Dlatego ruchy w grze wykonuje coraz
czesciej sama siec (od 0% do 70%), a etykieta to zawsze to, co zrobilby bot w tej sytuacji
(pomysl z algorytmu DAgger).
"""
import torch

from ..config import EnvConfig, RewardConfig
from ..env.core import RPSBatch
from .bots import HeuristicPolicy
from .model import ActorCritic


def pretrain_from_bot(model: ActorCritic, env_cfg: EnvConfig, reward_cfg: RewardConfig, device,
                      steps: int = 3000, n_games: int = 1024, lr: float = 1e-3, noise: float = 0.3,
                      seed: int = 0, autocast=None, log_every: int = 500):
    """Uczy aktora (bez krytyka) nasladowac bota. Zwraca liste (krok, strata)."""
    bot = HeuristicPolicy(env_cfg)
    G, N, D = n_games, env_cfg.num_agents, env_cfg.obs_dim
    env = RPSBatch(env_cfg, reward_cfg, n_games=G, device=device, seed=seed, auto_reset=True)
    optim = torch.optim.Adam(model.actor.parameters(), lr=lr)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    autocast = autocast or (lambda: torch.autocast("cpu", enabled=False))
    history = []

    for step in range(steps):
        obs = env.observe().reshape(G * N, D)
        target = bot.act(obs)
        with autocast():
            mean = model.actor(obs).float()
        loss = (mean - target).pow(2).sum(dim=-1).mean()
        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()

        with torch.no_grad():
            own_share = 0.7 * step / max(steps - 1, 1)  # ile ruchow wykonuje juz sama siec
            use_model = torch.rand(G * N, generator=gen, device=device) < own_share
            executed = torch.where(use_model[:, None], mean.detach(), target)
            executed = executed + noise * torch.randn(executed.shape, generator=gen, device=device)
            env.step(executed.view(G, N, 2))

        if step % log_every == 0 or step == steps - 1:
            history.append((step, float(loss.detach())))
            print(f"[imitacja] krok {step + 1:>5}/{steps} | blad wzgledem bota {history[-1][1]:.4f}", flush=True)
    return history
