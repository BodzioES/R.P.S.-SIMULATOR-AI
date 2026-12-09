"""Starting point: imitate the bot (imitation learning / behavior cloning).

For a few thousand steps the actor learns with plain supervised learning to reproduce the moves
of the heuristic bot: observation -> bot move (MSE loss). PPO and evolution then improve a sensible
strategy instead of inventing one from scratch.

The problem with plain copying: the network only sees situations the bot gets into, and its own
small mistakes lead to situations it has never seen. So the moves in the game are increasingly
made by the network itself (from 0% to 70%) while the label is always what the bot would do in
that situation (the idea behind DAgger).
"""
import torch

from ..config import EnvConfig, RewardConfig
from ..env.core import RPSBatch
from .bots import HeuristicPolicy
from .model import ActorCritic


def pretrain_from_bot(model: ActorCritic, env_cfg: EnvConfig, reward_cfg: RewardConfig, device,
                      steps: int = 3000, n_games: int = 1024, lr: float = 1e-3, noise: float = 0.3,
                      seed: int = 0, autocast=None, log_every: int = 500):
    """Trains the actor (not the critic) to imitate the bot. Returns a list of (step, loss)."""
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
            own_share = 0.7 * step / max(steps - 1, 1)  # share of moves already made by the network
            use_model = torch.rand(G * N, generator=gen, device=device) < own_share
            executed = torch.where(use_model[:, None], mean.detach(), target)
            executed = executed + noise * torch.randn(executed.shape, generator=gen, device=device)
            env.step(executed.view(G, N, 2))

        if step % log_every == 0 or step == steps - 1:
            history.append((step, float(loss.detach())))
            print(f"[imitation] step {step + 1:>5}/{steps} | error vs bot {history[-1][1]:.4f}", flush=True)
    return history
