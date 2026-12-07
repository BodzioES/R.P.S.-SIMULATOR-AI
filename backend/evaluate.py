"""Ocena wytrenowanego modelu dokladnie w warunkach z jego config.json.

  python evaluate.py --name rps-2.0
  python evaluate.py --name rps-2.0 --games 500
"""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.ai.evaluate import evaluate_self_play, evaluate_vs_random  # noqa: E402
from app.ai.policies import RandomPolicy, TrainedPolicy  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--games", type=int, default=200, help="gier na frakcje (vs losowi)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()

    policy = TrainedPolicy(Path("checkpoints") / a.name, device=a.device)
    env, rew = policy.env_cfg, policy.reward_cfg
    print(f"Model {policy.name}/{policy.file}: plansza {env.board_size:g}, {env.num_agents} agentow, "
          f"speed {env.speed}, epizod {env.episode_length}\n")

    vs = evaluate_vs_random(policy.act, env, rew, a.games, a.device)
    print(f"Model vs losowi : K/D {vs['kd']:.2f} (losowy ~1.00), przejec/gre {vs['kills_per_game']:.1f}, "
          f"udzial koncowy {vs['share']:.3f}, wygrane {vs['win_rate']:.2f}")
    for label, act in (("Model self-play", policy.act), ("Losowi         ", RandomPolicy(0).act)):
        sp = evaluate_self_play(act, env, rew, 3 * a.games, a.device)
        print(f"{label} : rozstrzygniete {sp['decisive_rate']:.2f}, srednia dlugosc "
              f"{sp['mean_length']:.0f}/{env.episode_length}, przejecia {sp['conversions']:.1f}")


if __name__ == "__main__":
    main()
