"""Evolutionary training: a population of networks, the best pass their weights on (no PPO).

Why: PPO fine-tuning after imitating the bot degraded the play in every run (rps-2.4 .. 2.8). Even
against bot-only opponents both the reward PPO optimizes and the K/D vs the bot went down.
Evolution sidesteps that: it uses neither gradients nor the reward function, only the score we
actually care about.

One generation:
  1. evaluation: each of the P members plays games_per_member games where its network controls one
     faction and the heuristic bot the other two; the same against random players; and self-play
     games where all factions play its network. All games run at once on the GPU and each member's
     network is one batched matrix product. fitness = the same score as for best_model
     (combined_score): K/D vs the bot, reduced when K/D vs random falls below the floor, when too few
     self-play games end, or when agents camp in the corners.
  2. selection: the elite_frac best survive unchanged; the rest are replaced by copies of random
     elites with a mutation (Gaussian noise on the actor weights).
  3. Each member has its own mutation strength sigma, which evolves too (a child gets the parent's
     sigma * exp(tau * N(0, 1))), so the population tunes how strongly to change the weights.

Evaluation noise: a single evaluation is noisy and taking the maximum of noisy scores favors the
lucky ones. So elites are re-evaluated every generation and their fitness is the mean of all their
evaluations. Every eval_every generations the best member (by that mean) gets the full evaluation,
as in PPO, and is saved as best_model.pt when it beats the best score so far.

By default the policy is board-symmetric (app/ai/symmetry.py).

Persona (persona_dim > 0, app/ai/model.py): every agent index has its own vector of a few numbers
appended to its observation, and each member evolves its own table of them together with the
weights. Agents then no longer act identically in identical situations (rps-evo-4 agents of one
faction stacked into a single ball). Starting from a model without a persona, the new inputs get
zero weights, so generation 0 plays exactly like the starting model.
"""
import copy
import dataclasses
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from ..config import CHECKPOINT_FORMAT, OBS_VERSION, EnvConfig, RewardConfig
from .bots import HeuristicPolicy
from .evaluate import (CORNER_MAX, DECISIVE_TARGET, RANDOM_KD_FLOOR, combined_score, evaluate_self_play,
                       evaluate_vs_heuristic, evaluate_vs_random, play)
from .imitation import pretrain_from_bot
from .model import ActorCritic
from .policies import RandomPolicy
from .symmetry import symmetrize
from .train import RunWriter, _now, _tensorboard


@dataclass
class EvolutionConfig:
    population: int = 32
    generations: int = 100
    games_per_member: int = 48       # games per member and generation (each faction equally often)
    elite_frac: float = 0.25         # share of the best that survive and become parents
    sigma_init: float = 0.01         # initial mutation strength (std of the weight noise)
    # rps-evo-3: with 1e-4 sigma decayed to ~0.0001 within ~90 generations and the population froze
    sigma_min: float = 2e-3
    sigma_max: float = 0.1
    sigma_tau: float = 0.2           # how fast sigma itself evolves
    imitation_steps: int = 3000      # start: imitate the bot (when there is no init_from)
    imitation_lr: float = 1e-3
    init_from: str = ""              # or start from another run's best_model.pt
    hidden: tuple = (256, 256)
    symmetric: bool = True           # move averaged over the 8 board rotations/reflections
    persona_dim: int = 4             # numbers per agent persona (0 = none, as in rps-evo-1..4)
    eval_every: int = 5              # generations between full evaluations
    eval_games_per_type: int = 64
    device: str = "auto"
    seed: int = 42


class Population:
    """P copies of the actor stored as stacked weights: Linear(i) -> W (P, out, in), b (P, out),
    plus the persona tables (P, N, persona_dim) when the base model has a persona."""

    def __init__(self, base: ActorCritic, size: int, symmetric: bool = False, fast: bool = False):
        self.symmetric, self.fast = symmetric, fast
        linears = [m for m in base.actor if isinstance(m, torch.nn.Linear)]
        self.W = [m.weight.detach().unsqueeze(0).repeat(size, 1, 1).contiguous() for m in linears]
        self.b = [m.bias.detach().unsqueeze(0).repeat(size, 1).contiguous() for m in linears]
        self.persona_dim = base.persona_dim
        self.persona = (base.persona.detach().unsqueeze(0).repeat(size, 1, 1).contiguous()
                        if base.persona_dim else None)
        self.size = size

    def params(self):
        return self.W + self.b + ([self.persona] if self.persona_dim else [])

    @torch.no_grad()
    def forward(self, obs):
        """obs (P, M, D) -> move (P, M, 2); tanh between layers, as in ActorCritic.

        With fast=True (GPU) it runs in bf16: ~1.5x faster, and the mutations (sigma >= 2e-3) are
        larger than the bf16 precision anyway. The full evaluation and the demo run in fp32.
        """
        x = obs
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.fast and obs.is_cuda):
            for i, (W, b) in enumerate(zip(self.W, self.b)):
                x = torch.baddbmm(b.unsqueeze(1), x, W.transpose(1, 2))
                if i < len(self.W) - 1:
                    x = torch.tanh(x)
        return x.float()

    @torch.no_grad()
    def act(self, flat):
        """flat (P * X, D), consecutive blocks of X rows belong to consecutive members -> move (P * X, 2)."""
        P = self.size
        if self.persona_dim:  # rows of member p: blocks of N agents -> append that member's persona
            N = self.persona.shape[1]
            x = flat.view(P, -1, N, flat.shape[-1])
            pers = self.persona[:, None].to(flat.dtype).expand(P, x.shape[1], N, self.persona_dim)
            flat = torch.cat([x, pers], dim=-1).reshape(-1, x.shape[-1] + self.persona_dim)
        D = flat.shape[-1]
        if not self.symmetric:
            return self.forward(flat.view(P, -1, D)).reshape(-1, 2)

        def batched(o8):  # (P*X, 8, D) -> (P*X, 8, 2): one product per member for all 8 versions
            return self.forward(o8.reshape(P, -1, D)).reshape(-1, 8, 2)

        return symmetrize(batched, flat, self.persona_dim)

    @torch.no_grad()
    def copy_and_mutate(self, child_idx, parent_idx, sigma, gen):
        """Children child_idx get the weights of parents parent_idx + noise of strength sigma (per child)."""
        for p in self.params():
            noise = torch.randn(p[child_idx].shape, generator=gen, device=p.device)
            s = sigma.view(-1, *([1] * (p.dim() - 1)))
            p[child_idx] = p[parent_idx] + s * noise

    def to_model(self, base: ActorCritic, i: int) -> ActorCritic:
        model = copy.deepcopy(base)
        linears = [m for m in model.actor if isinstance(m, torch.nn.Linear)]
        with torch.no_grad():
            for m, W, b in zip(linears, self.W, self.b):
                m.weight.copy_(W[i])
                m.bias.copy_(b[i])
            if self.persona_dim:
                model.persona.copy_(self.persona[i])
        return model

    def state(self):
        return {"W": self.W, "b": self.b, "persona": self.persona}

    def load_state(self, state):
        self.W, self.b = list(state["W"]), list(state["b"])
        self.persona = state.get("persona")


def evaluate_population(pop: Population, opponent_act, env_cfg, reward_cfg, games_per_member, device, seed):
    """K/D (P,) of each member: its network plays one faction, opponent_act the other two."""
    P, M = pop.size, games_per_member
    faction = torch.arange(P * M, device=device) % 3  # games of member p: indices p*M .. p*M+M-1
    res = play(pop.act, opponent_act, env_cfg, reward_cfg, faction, device, seed)
    kills = res["kills"][:, 0].view(P, M).sum(1)
    deaths = res["deaths"][:, 0].view(P, M).sum(1)
    return kills / deaths.clamp(min=1)


def population_self_play(pop: Population, env_cfg, reward_cfg, games_per_member, device, seed):
    """Self-play: all factions play the member's network. Returns (share of finished games (P,),
    share of agent time spent in corners (P,))."""
    P, M = pop.size, games_per_member
    res = play(pop.act, pop.act, env_cfg, reward_cfg, torch.full((P * M,), -1, device=device), device, seed)
    decisive = (res["winner"] >= 0).float().view(P, M).mean(1)
    corner = res["corner_steps"].view(P, M).sum(1) / res["model_steps"].view(P, M).sum(1).clamp(min=1)
    return decisive, corner


def population_fitness(kd_random, kd_bot, decisive_rate, corner_share):
    """The same criterion as for best_model (combined_score), for the whole population at once."""
    return (kd_bot.clamp(min=0) * (kd_random.clamp(min=0) / RANDOM_KD_FLOOR).clamp(max=1.0)
            * (decisive_rate.clamp(min=0) / DECISIVE_TARGET).clamp(max=1.0)
            * (CORNER_MAX / corner_share.clamp(min=1e-9)).clamp(max=1.0))


def evolve(run_name: str, env_cfg: EnvConfig = EnvConfig(), reward_cfg: RewardConfig = RewardConfig(),
           ecfg: EvolutionConfig = EvolutionConfig(), checkpoints_dir="checkpoints", log_dir="runs",
           resume: bool = False, env_overrides: dict | None = None):
    """env_overrides: EnvConfig fields changed for a new run, also on top of --init-from
    (e.g. {"ally_max_overlap": 0.35}: continue a model in new physics)."""
    run_dir = Path(checkpoints_dir) / run_name
    if resume:
        data = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        env_cfg = EnvConfig.from_dict(data["env"])
        reward_cfg = RewardConfig.from_dict(data["reward"])
    elif run_dir.exists() and any(run_dir.iterdir()):
        raise FileExistsError(f"{run_dir} already exists. Pick another --name or use --resume.")
    if ecfg.init_from and not resume:
        src = json.loads((Path(checkpoints_dir) / ecfg.init_from / "config.json").read_text(encoding="utf-8"))
        env_cfg = EnvConfig.from_dict(src["env"])  # starting from another run's weights = its game conditions
        reward_cfg = RewardConfig.from_dict(src["reward"])
    if env_overrides and not resume:
        env_cfg = dataclasses.replace(env_cfg, **env_overrides)
    if env_cfg.episode_length <= 0:
        raise ValueError("Training needs a finite episode_length.")

    device = torch.device("cuda" if ecfg.device == "auto" and torch.cuda.is_available()
                          else ("cpu" if ecfg.device == "auto" else ecfg.device))
    torch.manual_seed(ecfg.seed)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
    gen = torch.Generator(device=device)
    gen.manual_seed(ecfg.seed + 1)

    P = ecfg.population
    n_elite = max(1, round(P * ecfg.elite_frac))
    D = env_cfg.obs_dim
    run_dir.mkdir(parents=True, exist_ok=True)

    # --- base member (the critic and log_std only make the saved file a regular ActorCritic) ---
    if resume:
        base = ActorCritic.load(run_dir / "model.pt", device)
        ecfg.symmetric = bool(data["training"].get("symmetric", False))  # as in the existing run
        ecfg.persona_dim = base.persona_dim
    elif ecfg.init_from:
        base = ActorCritic.load(Path(checkpoints_dir) / ecfg.init_from / "best_model.pt", device)
        if base.persona_dim not in (0, ecfg.persona_dim):
            raise ValueError(f"{ecfg.init_from} has persona_dim {base.persona_dim}, requested {ecfg.persona_dim}")
    else:
        base = ActorCritic(D, list(ecfg.hidden)).to(device)
    base.symmetric = ecfg.symmetric

    def attach_persona(model):
        if ecfg.persona_dim and not model.persona_dim:
            model = model.with_persona(ecfg.persona_dim, env_cfg.num_agents, seed=ecfg.seed + 7)
        return model

    # imitation (below) trains the plain actor, so without imitation the persona is added right away
    if resume or ecfg.init_from or ecfg.imitation_steps <= 0:
        base = attach_persona(base)
    pop = Population(base, P, ecfg.symmetric, fast=True)
    sigma = torch.full((P,), ecfg.sigma_init, device=device)
    fit_sum = torch.zeros(P, device=device)   # sum of evaluations (for the mean)
    fit_n = torch.zeros(P, device=device)     # number of evaluations
    start_gen = 0

    if resume:
        state = torch.load(run_dir / "population.pt", map_location=device, weights_only=True)
        pop.load_state(state["pop"])
        sigma, fit_sum, fit_n, start_gen = state["sigma"], state["fit_sum"], state["fit_n"], state["generation"]
        data.setdefault("training_sessions", []).append(
            {"started": _now(), "extra_generations": ecfg.generations, "from_generation": start_gen})
        writer = RunWriter(run_dir, data)
    else:
        writer = RunWriter(run_dir, {
            "format": CHECKPOINT_FORMAT,
            "obs_version": OBS_VERSION,
            "name": run_name,
            "created": _now(),
            "env": env_cfg.to_dict(),
            "reward": reward_cfg.to_dict(),
            "obs_dim": D,
            "training": {"method": "evolution", **asdict(ecfg), "device": str(device)},
            "results": {},
        })
    best_score = writer.data.get("results", {}).get("best_score", -1.0)
    tb = _tensorboard(log_dir, run_name)

    print(f"Run: {run_dir.resolve()}")
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(device)})" if device.type == "cuda" else ""))
    print(f"Evolution: population {P}, elites {n_elite}, {ecfg.games_per_member} games per member "
          f"= {P * ecfg.games_per_member} games per generation, symmetric policy: "
          f"{'yes' if ecfg.symmetric else 'no'}, persona: {ecfg.persona_dim or 'none'}\n")

    if not resume and not ecfg.init_from and ecfg.imitation_steps > 0:
        print(f"Imitating the bot: {ecfg.imitation_steps} supervised steps...")
        history = pretrain_from_bot(base, env_cfg, reward_cfg, device, ecfg.imitation_steps,
                                    lr=ecfg.imitation_lr, seed=ecfg.seed + 3)
        writer.update_results(imitation={"steps": ecfg.imitation_steps, "loss": history})
        base = attach_persona(base)
        pop = Population(base, P, ecfg.symmetric, fast=True)
        print()
    if not resume:
        # member 0 = the unchanged start, the rest = start + mutation
        rest = torch.arange(1, P, device=device)
        pop.copy_and_mutate(rest, torch.zeros_like(rest), sigma[rest], gen)

    def full_eval(i, generation):
        nonlocal best_score
        model = pop.to_model(base, i).eval()
        act = lambda obs: model.act(obs, deterministic=True)  # noqa: E731
        n = ecfg.eval_games_per_type
        vs_r = evaluate_vs_random(act, env_cfg, reward_cfg, n, device)
        vs_h = evaluate_vs_heuristic(act, env_cfg, reward_cfg, n, device)
        sp = evaluate_self_play(act, env_cfg, reward_cfg, 2 * n, device)
        score = combined_score(vs_r["kd"], vs_h["kd"], sp["decisive_rate"], sp["corner_share"])
        model.save(run_dir / "model.pt")
        torch.save({"pop": pop.state(), "sigma": sigma, "fit_sum": fit_sum, "fit_n": fit_n,
                    "generation": generation}, run_dir / "population.pt")
        improved = score > best_score
        if improved:
            best_score = score
            model.save(run_dir / "best_model.pt")
            writer.update_results(best_score=score, best_at_generation=generation, best_vs_random=vs_r,
                                  best_vs_heuristic=vs_h, best_self_play=sp)
        writer.update_results(last_eval={"generation": generation, "score": score, "vs_random": vs_r,
                                         "vs_heuristic": vs_h, "self_play": sp},
                              generation=generation, updated=_now())
        if tb:
            tb.add_scalar("eval/score", score, generation)
            for prefix, res in (("vs_random", vs_r), ("vs_heuristic", vs_h), ("self_play", sp)):
                for k, v in res.items():
                    tb.add_scalar(f"eval/{prefix}_{k}", v, generation)
        print(f"[eval]  generation {generation:>4} | member {i:>3} | K/D vs random {vs_r['kd']:.2f} | "
              f"K/D vs bot {vs_h['kd']:.2f} (target > 1.0) | self-play finished {sp['decisive_rate']:.2f}, "
              f"in corners {sp['corner_share']:.2f}, allies stacked {sp['stacking']:.2f}, touching {sp['touching']:.2f} | score {score:.2f}"
              + ("  <- new best_model" if improved else ""), flush=True)

    bot = HeuristicPolicy(env_cfg).act
    t0 = time.time()
    last_gen = start_gen + ecfg.generations
    for g in range(start_gen, last_gen):
        t_gen = time.time()
        seed = ecfg.seed * 1000 + g
        kd_h = evaluate_population(pop, bot, env_cfg, reward_cfg, ecfg.games_per_member, device, seed)
        kd_r = evaluate_population(pop, RandomPolicy(seed).act, env_cfg, reward_cfg, ecfg.games_per_member,
                                   device, seed + 500)
        dec, corner = population_self_play(pop, env_cfg, reward_cfg, ecfg.games_per_member, device, seed + 900)
        fitness = population_fitness(kd_r, kd_h, dec, corner)
        fit_sum += fitness
        fit_n += 1
        fit = fit_sum / fit_n

        order = torch.argsort(fit, descending=True)
        elite, losers = order[:n_elite], order[n_elite:]
        best = int(elite[0])

        fl = fit.tolist()
        print(f"gen {g + 1:>4}/{last_gen} | {time.time() - t_gen:4.1f} s | score: max {float(fitness.max()):.2f}, "
              f"mean {float(fitness.mean()):.2f} | mean K/D: bot {float(kd_h.mean()):.2f}, "
              f"random {float(kd_r.mean()):.2f} | self-play finished {float(dec.mean()):.2f}, "
              f"in corners {float(corner.mean()):.2f} | best {fl[best]:.2f} ({int(fit_n[best])} evals) | "
              f"elite mean {float(fit[elite].mean()):.2f} | median sigma {float(sigma.median()):.4f}", flush=True)
        if tb:
            tb.add_scalar("evo/fitness_max", float(fitness.max()), g + 1)
            tb.add_scalar("evo/fitness_mean", float(fitness.mean()), g + 1)
            tb.add_scalar("evo/kd_bot_mean", float(kd_h.mean()), g + 1)
            tb.add_scalar("evo/kd_random_mean", float(kd_r.mean()), g + 1)
            tb.add_scalar("evo/selfplay_decisive_mean", float(dec.mean()), g + 1)
            tb.add_scalar("evo/selfplay_corner_mean", float(corner.mean()), g + 1)
            tb.add_scalar("evo/best_avg_fitness", fl[best], g + 1)
            tb.add_scalar("evo/elite_avg_fitness", float(fit[elite].mean()), g + 1)
            tb.add_scalar("evo/sigma_median", float(sigma.median()), g + 1)

        if (g + 1) % ecfg.eval_every == 0 or g + 1 == last_gen:
            full_eval(best, g + 1)
        if g + 1 == last_gen:
            break

        # --- next generation: the losers get the weights of random elites + a mutation ---
        parents = elite[torch.randint(0, n_elite, (len(losers),), generator=gen, device=device)]
        child_sigma = sigma[parents] * torch.exp(
            ecfg.sigma_tau * torch.randn(len(losers), generator=gen, device=device))
        child_sigma = child_sigma.clamp(ecfg.sigma_min, ecfg.sigma_max)
        pop.copy_and_mutate(losers, parents, child_sigma, gen)
        sigma[losers] = child_sigma
        fit_sum[losers] = 0
        fit_n[losers] = 0

    writer.update_results(finished=_now())
    if tb:
        tb.close()
    print(f"\nDone in {(time.time() - t0) / 60:.1f} min. Best score: {best_score:.2f} (best_model.pt)")
    print(f"TensorBoard: tensorboard --logdir {Path(log_dir).resolve()}")
