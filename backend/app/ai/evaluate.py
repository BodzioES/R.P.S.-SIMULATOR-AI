"""Policy evaluation (all games at once, on the CPU or the GPU).

Metric: K/D (conversions / losses) of the model-controlled agents when one faction plays the model
and the other two play an opponent. It is measured against two opponents:
  - random players: an easy opponent, a good model should clearly exploit it,
  - the heuristic bot ("chase the prey, flee from a close predator"): a competent opponent.
    K/D > 1 means the model plays better than this simple strategy.
A player identical to its opponent has K/D ~ 1.0 (the game is symmetric).

combined_score() picks best_model: K/D vs the bot, penalized when K/D vs random drops below 2,
when fewer than 90% of self-play games end, or when agents camp in the corners.

Note: the final faction share is NOT a good measure of skill. In RPS a faction that wipes out its
prey too fast is left with nobody to keep its predator in check and usually loses the whole game
(the RPS paradox). The share is logged for information only.
"""

import torch

from ..config import EnvConfig, RewardConfig
from ..env.core import RPSBatch
from .bots import HeuristicPolicy
from .policies import RandomPolicy

CORNER_DIST = 2.0  # an agent is "in a corner" when it is closer than this to two walls at once
# Two allies are "stacked" when their centers are closer than one agent radius (more than half
# overlapping). stacking = mean number of allies stacked on a model agent per step. rps-evo-4
# agents of one faction collapse into a single ball while chasing; the persona should lower it.
STACK_DIST_RADII = 1.0
# touching = centers closer than one diameter. With pushed allies (ally_max_overlap < 0.5) stacking is
# ~0 by physics, and touching shows whether a faction still moves as one tight cluster.
TOUCH_DIST_RADII = 2.0


@torch.no_grad()
def play(act, opponent_act, env_cfg: EnvConfig, reward_cfg: RewardConfig, model_faction, device="cpu", seed=0):
    """Plays G = len(model_faction) games at once, each until it first ends.

    model_faction (G,): which faction plays the model in game g (-1 = all of them, self-play).
    The remaining factions are played by opponent_act. Returns a dict of per-game tensors.
    """
    model_faction = torch.as_tensor(model_faction, device=device)
    G, N = len(model_faction), env_cfg.num_agents
    env = RPSBatch(env_cfg, reward_cfg, n_games=G, device=device, seed=seed)
    active = torch.ones(G, dtype=torch.bool, device=device)
    kills = torch.zeros(G, 2, device=device)   # [model, opponent]
    deaths = torch.zeros(G, 2, device=device)
    length = torch.zeros(G, dtype=torch.long, device=device)
    winner = torch.full((G,), -1, dtype=torch.long, device=device)
    final = torch.zeros(G, 3, dtype=torch.long, device=device)
    conversions = torch.zeros(G, dtype=torch.long, device=device)
    corner_steps = torch.zeros(G, device=device)  # model-agent steps spent in a corner
    model_steps = torch.zeros(G, device=device)
    stacked = torch.zeros(G, device=device)       # sum over steps of stacked allies of model agents
    touching = torch.zeros(G, device=device)      # the same for allies that touch
    eye = torch.eye(N, dtype=torch.bool, device=device)
    stack_dist = STACK_DIST_RADII * env_cfg.agent_radius

    max_steps = env_cfg.episode_length if env_cfg.episode_length > 0 else 1000
    for _ in range(max_steps):  # fixed number of steps -> no GPU synchronization inside the loop
        obs = env.observe()
        is_model = (model_faction[:, None] < 0) | (env.types == model_faction[:, None])  # (G, N)
        flat = obs.reshape(G * N, -1)
        own = act(flat).reshape(G, N, 2)
        other = own if opponent_act is act else opponent_act(flat).reshape(G, N, 2)  # self-play: once
        actions = torch.where(is_model[..., None], own, other)
        _, term, trunc, info = env.step(actions)
        a = active[:, None]
        in_corner = (torch.minimum(env.pos - env.lo, env.hi - env.pos) < CORNER_DIST).all(dim=-1)  # (G, N)
        corner_steps += (in_corner & is_model & a).sum(dim=1)
        model_steps += (is_model & a).sum(dim=1)
        ally_d = torch.cdist(env.pos, env.pos).masked_fill(eye | (env.types[:, :, None] != env.types[:, None, :]),
                                                           float("inf"))
        mine = is_model & a
        stacked += ((ally_d < stack_dist).sum(dim=-1) * mine).sum(dim=1)
        touching += ((ally_d < TOUCH_DIST_RADII * env_cfg.agent_radius).sum(dim=-1) * mine).sum(dim=1)
        for col, who in ((0, is_model), (1, ~is_model)):
            kills[:, col] += (info["captures"] * (who & a)).sum(dim=1)
            deaths[:, col] += (info["converted"] & who & a).sum(dim=1)
        ended = active & (term | trunc)
        length = torch.where(ended, env.steps, length)
        winner = torch.where(ended, info["winner"], winner)
        final = torch.where(ended[:, None], info["populations"], final)
        conversions = torch.where(ended, env.total_conversions, conversions)
        active &= ~ended
    return {"kills": kills, "deaths": deaths, "length": length, "winner": winner, "final": final,
            "conversions": conversions, "corner_steps": corner_steps, "model_steps": model_steps,
            "stacked": stacked, "touching": touching}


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


RANDOM_KD_FLOOR = 2.0   # below this K/D vs random the score is reduced proportionally
DECISIVE_TARGET = 0.9   # below this share of finished self-play games the score is reduced
CORNER_MAX = 0.2        # above this share of time in corners (self-play) the score is reduced; bot: ~0.14


def combined_score(kd_random: float, kd_heuristic: float, decisive_rate: float = 1.0,
                   corner_share: float = 0.0) -> float:
    """Score used to pick best_model: what counts is K/D vs the bot.

    K/D vs random is only a floor (RANDOM_KD_FLOOR): above it gives nothing more, so a model cannot
    "make up" for weak play against the bot by farming random players.
    decisive_rate (self-play) is a floor too: rps-evo-1 had K/D ~4 vs the bot but played so
    defensively that only 20% of its self-play games ended (factions circled forever).
    corner_share (self-play): rps-evo-2 spent 51% of the time in corners (the bot: 14%) and ended 91%
    of its games in the same quadrant. Above CORNER_MAX the score shrinks as CORNER_MAX / share.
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
        "stacking": float(res["stacked"].sum() / res["model_steps"].sum().clamp(min=1)),
        "touching": float(res["touching"].sum() / res["model_steps"].sum().clamp(min=1)),
    }
