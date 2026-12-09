"""PPO training of the RPS model (on the GPU, one network shared by all agents).

Examples (from backend/, with the .venv active):
  python run_training.py --name rps-2.0                          # 32M game steps by default
  python run_training.py --name rps-2.0-test --steps 2000000     # quick test of the whole pipeline
  python run_training.py --name rps-2.0 --resume --steps 16000000   # continue training
  python run_training.py --name rps-2.7 --steps 4000000 --opponent-mix 0 0 1   # train vs the bot only
Progress:  tensorboard --logdir runs
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.ai.train import TrainConfig, train  # noqa: E402
from app.config import EnvConfig, RewardConfig  # noqa: E402


def main():
    env_d, train_d = EnvConfig(), TrainConfig()
    p = argparse.ArgumentParser(description="RPS Simulator AI - PPO training on the GPU")
    p.add_argument("--name", required=True, help="run name -> checkpoints/<name>/")
    p.add_argument("--resume", action="store_true", help="continue an existing run (conditions from its config.json)")
    p.add_argument("--steps", type=int, default=train_d.total_steps, help="total game steps (all games)")
    p.add_argument("--games", type=int, default=train_d.n_games, help="games simulated at once on the GPU")
    p.add_argument("--rollout", type=int, default=train_d.n_steps, help="steps per PPO iteration")
    p.add_argument("--eval-every", type=int, default=train_d.eval_every_steps, help="game steps between evaluations")
    p.add_argument("--lr", type=float, default=train_d.learning_rate,
                   help="PPO learning rate (the default is for fine-tuning after imitation; from scratch: 5e-4)")
    p.add_argument("--imitation-steps", type=int, default=train_d.imitation_steps,
                   help="start by imitating the bot (0 = from scratch)")
    p.add_argument("--opponent-mix", type=float, nargs=3, default=train_d.opponent_mix,
                   metavar=("SELF", "RANDOM", "BOT"),
                   help="opponent shares in training, e.g. 0 0 1 = bot only (normalized to sum 1)")
    p.add_argument("--device", default=train_d.device, choices=["auto", "cuda", "cpu"])
    p.add_argument("--seed", type=int, default=train_d.seed)
    # game conditions (ignored with --resume)
    p.add_argument("--board-size", type=float, default=env_d.board_size)
    p.add_argument("--agents-per-type", type=int, default=env_d.agents_per_type)
    p.add_argument("--episode-length", type=int, default=env_d.episode_length)
    p.add_argument("--speed", type=float, default=env_d.speed)
    a = p.parse_args()

    env_cfg = EnvConfig(board_size=a.board_size, agents_per_type=a.agents_per_type,
                        episode_length=a.episode_length, speed=a.speed)
    tcfg = TrainConfig(total_steps=a.steps, n_games=a.games, n_steps=a.rollout, eval_every_steps=a.eval_every,
                       learning_rate=a.lr, imitation_steps=a.imitation_steps, opponent_mix=list(a.opponent_mix),
                       device=a.device, seed=a.seed)
    train(a.name, env_cfg, RewardConfig(), tcfg, resume=a.resume)


if __name__ == "__main__":
    main()
