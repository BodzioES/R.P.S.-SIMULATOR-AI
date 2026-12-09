"""Trening modelu RPS (PPO na GPU, wspolna siec dla wszystkich agentow).

Przyklady (z katalogu backend/, z aktywnym .venv):
  python run_training.py --name rps-2.0                          # domyslnie 32 mln krokow gry
  python run_training.py --name rps-2.0-test --steps 2000000     # szybki test calego potoku
  python run_training.py --name rps-2.0 --resume --steps 16000000   # dotrenowanie
  python run_training.py --name rps-2.7 --steps 4000000 --opponent-mix 0 0 1   # trening tylko vs bot
Postep:  tensorboard --logdir runs
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.ai.train import TrainConfig, train  # noqa: E402
from app.config import EnvConfig, RewardConfig  # noqa: E402


def main():
    env_d, train_d = EnvConfig(), TrainConfig()
    p = argparse.ArgumentParser(description="RPS Simulator AI - trening PPO na GPU")
    p.add_argument("--name", required=True, help="nazwa runu -> checkpoints/<name>/")
    p.add_argument("--resume", action="store_true", help="dotrenuj istniejacy run (warunki z jego config.json)")
    p.add_argument("--steps", type=int, default=train_d.total_steps, help="kroki gry lacznie (wszystkie gry)")
    p.add_argument("--games", type=int, default=train_d.n_games, help="gry liczone naraz na GPU")
    p.add_argument("--rollout", type=int, default=train_d.n_steps, help="kroki na iteracje PPO")
    p.add_argument("--eval-every", type=int, default=train_d.eval_every_steps, help="kroki gry miedzy ewaluacjami")
    p.add_argument("--lr", type=float, default=train_d.learning_rate,
                   help="tempo uczenia PPO (domyslne jest do dostrajania po imitacji; od zera: 5e-4)")
    p.add_argument("--imitation-steps", type=int, default=train_d.imitation_steps,
                   help="start od nasladowania bota (0 = start od zera)")
    p.add_argument("--opponent-mix", type=float, nargs=3, default=train_d.opponent_mix,
                   metavar=("SELF", "LOSOWI", "BOT"),
                   help="udzialy przeciwnikow w treningu, np. 0 0 1 = sam bot (normalizowane do sumy 1)")
    p.add_argument("--device", default=train_d.device, choices=["auto", "cuda", "cpu"])
    p.add_argument("--seed", type=int, default=train_d.seed)
    # warunki gry (ignorowane przy --resume)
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
