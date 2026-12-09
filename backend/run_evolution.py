"""Trening ewolucyjny modelu RPS (populacja sieci, bez PPO) - patrz app/ai/evolve.py.

Przyklady (z katalogu backend/, z aktywnym .venv):
  python run_evolution.py --name rps-evo-1                          # imitacja bota + 100 pokolen
  python run_evolution.py --name rps-evo-1 --init-from rps-2.6      # start z best_model.pt innego runu
  python run_evolution.py --name rps-evo-1 --resume --generations 50   # kolejne pokolenia
Postep:  tensorboard --logdir runs
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.ai.evolve import EvolutionConfig, evolve  # noqa: E402
from app.config import EnvConfig, RewardConfig  # noqa: E402


def main():
    d = EvolutionConfig()
    p = argparse.ArgumentParser(description="RPS Simulator AI - trening ewolucyjny na GPU")
    p.add_argument("--name", required=True, help="nazwa runu -> checkpoints/<name>/")
    p.add_argument("--resume", action="store_true", help="kontynuuj istniejacy run (population.pt)")
    p.add_argument("--generations", type=int, default=d.generations, help="liczba pokolen (przy --resume: dodatkowych)")
    p.add_argument("--population", type=int, default=d.population, help="liczba sieci w populacji")
    p.add_argument("--games", type=int, default=d.games_per_member, help="gier na osobnika w pokoleniu")
    p.add_argument("--elite-frac", type=float, default=d.elite_frac, help="ulamek najlepszych, ktorzy przezywaja")
    p.add_argument("--sigma", type=float, default=d.sigma_init, help="poczatkowa sila mutacji wag")
    p.add_argument("--sigma-min", type=float, default=d.sigma_min, help="dolna granica sily mutacji")
    p.add_argument("--no-symmetric", action="store_true",
                   help="bez usredniania ruchu po obrotach/odbiciach planszy (jak rps-evo-1..3)")
    p.add_argument("--eval-every", type=int, default=d.eval_every, help="pokolen miedzy pelnymi ewaluacjami")
    p.add_argument("--init-from", default=d.init_from, help="start z best_model.pt podanego runu (bez imitacji)")
    p.add_argument("--imitation-steps", type=int, default=d.imitation_steps)
    p.add_argument("--device", default=d.device, choices=["auto", "cuda", "cpu"])
    p.add_argument("--seed", type=int, default=d.seed)
    a = p.parse_args()

    ecfg = EvolutionConfig(population=a.population, generations=a.generations, games_per_member=a.games,
                           elite_frac=a.elite_frac, sigma_init=a.sigma, sigma_min=a.sigma_min,
                           symmetric=not a.no_symmetric, eval_every=a.eval_every,
                           init_from=a.init_from, imitation_steps=a.imitation_steps, device=a.device, seed=a.seed)
    evolve(a.name, EnvConfig(), RewardConfig(), ecfg, resume=a.resume)


if __name__ == "__main__":
    main()
