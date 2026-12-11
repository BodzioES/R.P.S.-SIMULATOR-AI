"""Evaluates a trained model in exactly the conditions from its config.json.

  python evaluate.py --name rps-evo-4
  python evaluate.py --name rps-evo-4 --games 500

Prints, for the model vs random players, vs the heuristic bot and in self-play: K/D, wins / losses /
time limits (overall and per faction played), which faction wins self-play, how many allies stack
on top of each agent (stacked = more than half overlapping, touching = closer than one diameter;
lower = more spread out), and how long the games last in
seconds at demo speed (one step per DEMO_TICK_SECONDS).
"""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.ai.bots import HeuristicPolicy  # noqa: E402
from app.ai.evaluate import combined_score, play  # noqa: E402
from app.ai.policies import RandomPolicy, TrainedPolicy  # noqa: E402
from app.config import DEMO_TICK_SECONDS  # noqa: E402
from app.env.core import TYPE_NAMES  # noqa: E402


def seconds(res):
    s = res["length"].float() * DEMO_TICK_SECONDS
    return f"{s.mean():4.1f} s (median {s.median():4.1f}, min {s.min():4.1f}, max {s.max():4.1f})"


def vs_report(label, act, opponent_act, env, rew, games_per_type, device, seed):
    """One faction plays `act`, the other two `opponent_act`; each faction equally often."""
    faction = torch.arange(3 * games_per_type, device=device) % 3
    res = play(act, opponent_act, env, rew, faction, device, seed)
    k, d = res["kills"].sum(0), res["deaths"].sum(0)
    kd = float(k[0] / d[0].clamp(min=1))
    win = res["winner"] == faction
    limit = res["winner"] < 0
    per_faction = "  ".join(f"{TYPE_NAMES[f]} {win[faction == f].float().mean():4.0%}" for f in range(3))
    print(f"{label:<17}: K/D {kd:5.2f} | win {win.float().mean():4.0%}, loss {(~win & ~limit).float().mean():4.0%}, "
          f"time limit {limit.float().mean():4.0%} | win as {per_faction} | game {seconds(res)}")
    return kd


def self_play_report(label, act, env, rew, n_games, device, seed):
    res = play(act, act, env, rew, torch.full((n_games,), -1), device, seed)
    w = res["winner"]
    winners = "  ".join(f"{TYPE_NAMES[f]} {(w == f).float().mean():4.0%}" for f in range(3))
    corner = float(res["corner_steps"].sum() / res["model_steps"].sum().clamp(min=1))
    steps = res["model_steps"].sum().clamp(min=1)
    stacking, touching = float(res["stacked"].sum() / steps), float(res["touching"].sum() / steps)
    print(f"{label:<17}: winner {winners}  none (time limit) {(w < 0).float().mean():4.0%} | "
          f"conversions {res['conversions'].float().mean():4.1f} | in corners {corner:.2f} | "
          f"allies stacked {stacking:.2f}, touching {touching:.2f} | game {seconds(res)}")
    return float((w >= 0).float().mean()), corner


def main():
    p = argparse.ArgumentParser(description="RPS Simulator AI - model evaluation")
    p.add_argument("--name", required=True, help="run name in checkpoints/")
    p.add_argument("--games", type=int, default=200, help="games per faction (vs opponents)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()

    policy = TrainedPolicy(Path("checkpoints") / a.name, device=a.device)
    env, rew = policy.env_cfg, policy.reward_cfg
    n, dev = a.games, a.device
    print(f"Model {policy.name}/{policy.file}: board {env.board_size:g}, {env.num_agents} agents, "
          f"speed {env.speed}, episode {env.episode_length} steps "
          f"(max {env.episode_length * DEMO_TICK_SECONDS:.1f} s in the demo)\n")

    random_act, bot_act = RandomPolicy(0).act, HeuristicPolicy(env).act
    kd_r = vs_report("Model vs random", policy.act, random_act, env, rew, n, dev, 10_000)
    kd_h = vs_report("Model vs bot", policy.act, bot_act, env, rew, n, dev, 30_000)
    vs_report("Bot vs random", bot_act, random_act, env, rew, n, dev, 10_000)
    print()
    decisive, corner = self_play_report("Model self-play", policy.act, env, rew, 3 * n, dev, 20_000)
    self_play_report("Bot self-play", bot_act, env, rew, 3 * n, dev, 20_000)
    self_play_report("Random self-play", random_act, env, rew, 3 * n, dev, 20_000)
    print(f"\nScore (combined_score): {combined_score(kd_r, kd_h, decisive, corner):.2f}")


if __name__ == "__main__":
    main()
