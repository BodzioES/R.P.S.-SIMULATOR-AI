"""Evolutionary training of the RPS model (a population of networks, no PPO) - see app/ai/evolve.py.

Examples (from backend/, with the .venv active):
  python run_evolution.py --name rps-evo-1                          # imitate the bot + 100 generations
  python run_evolution.py --name rps-evo-4 --init-from rps-2.6      # start from another run's best_model.pt
  python run_evolution.py --name rps-evo-4 --resume --generations 50   # more generations
  python run_evolution.py --name rps-evo-5 --init-from rps-evo-4    # adds a 4-number persona per agent
  python run_evolution.py --name x --init-from rps-evo-4 --persona 0   # without a persona
  python run_evolution.py --name rps-evo-6 --init-from rps-evo-5 --ally-overlap 0.35   # allies pushed apart
Progress:  tensorboard --logdir runs
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.ai.evolve import EvolutionConfig, evolve  # noqa: E402
from app.config import EnvConfig, RewardConfig  # noqa: E402


def main():
    d = EvolutionConfig()
    p = argparse.ArgumentParser(description="RPS Simulator AI - evolutionary training on the GPU")
    p.add_argument("--name", required=True, help="run name -> checkpoints/<name>/")
    p.add_argument("--resume", action="store_true", help="continue an existing run (population.pt)")
    p.add_argument("--generations", type=int, default=d.generations, help="number of generations (with --resume: additional)")
    p.add_argument("--population", type=int, default=d.population, help="number of networks in the population")
    p.add_argument("--games", type=int, default=d.games_per_member, help="games per member and generation")
    p.add_argument("--elite-frac", type=float, default=d.elite_frac, help="share of the best that survive")
    p.add_argument("--sigma", type=float, default=d.sigma_init, help="initial weight mutation strength")
    p.add_argument("--sigma-min", type=float, default=d.sigma_min, help="lower bound of the mutation strength")
    p.add_argument("--no-symmetric", action="store_true",
                   help="do not average the move over board rotations/reflections (as in rps-evo-1..3)")
    p.add_argument("--persona", type=int, default=d.persona_dim,
                   help="numbers in each agent's persona vector (0 = no persona, as in rps-evo-1..4)")
    p.add_argument("--ally-overlap", type=float, default=None,
                   help="how deep allies may overlap (share of the diameter, e.g. 0.35); deeper is pushed "
                        "apart. Default: as in the --init-from model (1.0 = no pushing)")
    p.add_argument("--eval-every", type=int, default=d.eval_every, help="generations between full evaluations")
    p.add_argument("--init-from", default=d.init_from, help="start from best_model.pt of the given run (no imitation)")
    p.add_argument("--imitation-steps", type=int, default=d.imitation_steps)
    p.add_argument("--device", default=d.device, choices=["auto", "cuda", "cpu"])
    p.add_argument("--seed", type=int, default=d.seed)
    a = p.parse_args()

    ecfg = EvolutionConfig(population=a.population, generations=a.generations, games_per_member=a.games,
                           elite_frac=a.elite_frac, sigma_init=a.sigma, sigma_min=a.sigma_min,
                           symmetric=not a.no_symmetric, persona_dim=a.persona, eval_every=a.eval_every,
                           init_from=a.init_from, imitation_steps=a.imitation_steps, device=a.device, seed=a.seed)
    overrides = {} if a.ally_overlap is None else {"ally_max_overlap": a.ally_overlap}
    evolve(a.name, EnvConfig(), RewardConfig(), ecfg, resume=a.resume, env_overrides=overrides)


if __name__ == "__main__":
    main()
