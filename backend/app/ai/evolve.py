"""Trening ewolucyjny: populacja sieci, najlepsze przekazuja wagi slabszym (bez PPO).

Dlaczego: PPO po imitacji bota w kazdym tescie (rps-2.4..2.8) psulo gre - nawet przy samych
przeciwnikach-botach spadala zarowno nagroda, ktora PPO optymalizuje, jak i K/D vs bot.
Ewolucja omija ten problem: nie uzywa gradientu ani funkcji nagrody, tylko bezposrednio
wyniku, o ktory chodzi (K/D vs bot, przy zachowanej grze z losowymi).

Jedno pokolenie:
  1. ocena: kazdy z P osobnikow gra games_per_member gier (jego siec steruje jedna frakcja,
     bot heurystyczny dwiema pozostalymi). Wszystkie P * games_per_member gier liczone naraz
     na GPU, siec kazdego osobnika liczona jednym batchowanym mnozeniem macierzy.
     To samo vs gracze losowi. fitness = wynik jak przy wyborze best_model (combined_score):
     K/D vs bot, karany, gdy K/D vs losowi spada ponizej progu albo gdy w self-play (wszystkie
     frakcje gra ta sama siec) za malo gier sie konczy albo agenci za dlugo siedza w katach.
  2. selekcja: elite_frac najlepszych przezywa bez zmian; reszte zastepuja kopie losowych elit
     z mutacja (szum gaussowski na wagach aktora).
  3. Kazdy osobnik ma wlasna sile mutacji sigma, ktora tez ewoluuje (dziecko dostaje
     sigma rodzica * exp(tau * N(0, 1))), wiec populacja sama dobiera, jak mocno zmieniac wagi.

Szum oceny: jedna ocena jest szumna, a wybieranie maksimum z szumnych wynikow faworyzuje
szczesciarzy. Dlatego elity sa oceniane ponownie w kazdym pokoleniu, a ich fitness to srednia
ze wszystkich ocen. Co eval_every pokolen najlepszy osobnik (wg sredniej) przechodzi pelna
ewaluacje jak w PPO i, jesli bije dotychczasowy wynik, zostaje zapisany jako best_model.pt.
"""
import copy
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from ..config import CHECKPOINT_FORMAT, OBS_VERSION, EnvConfig, RewardConfig
from .bots import HeuristicPolicy
from .evaluate import CORNER_MAX, DECISIVE_TARGET, RANDOM_KD_FLOOR, combined_score, evaluate_self_play, evaluate_vs_heuristic, evaluate_vs_random, play
from .imitation import pretrain_from_bot
from .model import ActorCritic
from .policies import RandomPolicy
from .symmetry import symmetrize
from .train import RunWriter, _now, _tensorboard


@dataclass
class EvolutionConfig:
    population: int = 32
    generations: int = 100
    games_per_member: int = 48       # gier na osobnika w pokoleniu (po rowno kazda frakcja)
    elite_frac: float = 0.25         # ile najlepszych przezywa i zostaje rodzicami
    sigma_init: float = 0.01         # poczatkowa sila mutacji (odchylenie szumu na wagach)
    # rps-evo-3: przy 1e-4 sigma zjechala do ~0.0001 w ~90 pokolen i populacja przestala sie zmieniac
    sigma_min: float = 2e-3
    sigma_max: float = 0.1
    sigma_tau: float = 0.2           # jak szybko ewoluuje sama sigma
    imitation_steps: int = 3000      # start: imitacja bota (gdy brak init_from)
    imitation_lr: float = 1e-3
    init_from: str = ""              # albo start z best_model.pt innego runu
    hidden: tuple = (256, 256)
    symmetric: bool = True           # ruch usredniany po 8 obrotach/odbiciach planszy (app/ai/symmetry.py)
    eval_every: int = 5              # pokolen miedzy pelnymi ewaluacjami
    eval_games_per_type: int = 64
    device: str = "auto"
    seed: int = 42


class Population:
    """P kopii aktora jako stos wag: Linear(i) -> W (P, out, in), b (P, out)."""

    def __init__(self, base: ActorCritic, size: int, symmetric: bool = False, fast: bool = False):
        self.symmetric, self.fast = symmetric, fast
        linears = [m for m in base.actor if isinstance(m, torch.nn.Linear)]
        self.W = [m.weight.detach().unsqueeze(0).repeat(size, 1, 1).contiguous() for m in linears]
        self.b = [m.bias.detach().unsqueeze(0).repeat(size, 1).contiguous() for m in linears]
        self.size = size

    def params(self):
        return self.W + self.b

    @torch.no_grad()
    def forward(self, obs):
        """obs (P, M, D) -> ruch (P, M, 2); tanh miedzy warstwami jak w ActorCritic.

        Przy fast=True (GPU) liczone w bf16: ~1.5x szybciej, a mutacje (sigma >= 2e-3) sa i tak
        wieksze niz dokladnosc bf16. Pelna ewaluacja i demo licza w fp32 (ActorCritic.act).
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
        """flat (P * X, D), kolejne bloki po X naleza do kolejnych osobnikow -> ruch (P * X, 2)."""
        P, D = self.size, flat.shape[-1]
        if not self.symmetric:
            return self.forward(flat.view(P, -1, D)).reshape(-1, 2)

        def batched(o8):  # (P*X, 8, D) -> (P*X, 8, 2), jedno mnozenie na osobnika dla wszystkich 8 wersji
            return self.forward(o8.reshape(P, -1, D)).reshape(-1, 8, 2)

        return symmetrize(batched, flat)

    @torch.no_grad()
    def copy_and_mutate(self, child_idx, parent_idx, sigma, gen):
        """Dzieci child_idx dostaja wagi rodzicow parent_idx + szum o sile sigma (per dziecko)."""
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
        return model

    def state(self):
        return {"W": self.W, "b": self.b}

    def load_state(self, state):
        self.W, self.b = list(state["W"]), list(state["b"])


def evaluate_population(pop: Population, opponent_act, env_cfg, reward_cfg, games_per_member, device, seed):
    """K/D (P,) kazdego osobnika: jego siec gra jedna frakcja, opponent_act dwiema pozostalymi."""
    P, M = pop.size, games_per_member
    faction = (torch.arange(P * M, device=device) % 3)  # gry osobnika p: indeksy p*M .. p*M+M-1

    res = play(pop.act, opponent_act, env_cfg, reward_cfg, faction, device, seed)
    kills = res["kills"][:, 0].view(P, M).sum(1)
    deaths = res["deaths"][:, 0].view(P, M).sum(1)
    return kills / deaths.clamp(min=1)


def population_self_play(pop: Population, env_cfg, reward_cfg, games_per_member, device, seed):
    """Self-play: wszystkie frakcje gra siec osobnika. Zwraca (odsetek gier rozstrzygnietych (P,),
    udzial czasu agentow w kacie (P,))."""
    P, M = pop.size, games_per_member

    res = play(pop.act, pop.act, env_cfg, reward_cfg, torch.full((P * M,), -1, device=device), device, seed)
    decisive = (res["winner"] >= 0).float().view(P, M).mean(1)
    corner = res["corner_steps"].view(P, M).sum(1) / res["model_steps"].view(P, M).sum(1).clamp(min=1)
    return decisive, corner


def population_fitness(kd_random, kd_bot, decisive_rate, corner_share):
    """To samo kryterium co przy wyborze best_model (combined_score), dla calej populacji naraz."""
    return (kd_bot.clamp(min=0) * (kd_random.clamp(min=0) / RANDOM_KD_FLOOR).clamp(max=1.0)
            * (decisive_rate.clamp(min=0) / DECISIVE_TARGET).clamp(max=1.0)
            * (CORNER_MAX / corner_share.clamp(min=1e-9)).clamp(max=1.0))


def evolve(run_name: str, env_cfg: EnvConfig = EnvConfig(), reward_cfg: RewardConfig = RewardConfig(),
           ecfg: EvolutionConfig = EvolutionConfig(), checkpoints_dir="checkpoints", log_dir="runs",
           resume: bool = False):
    run_dir = Path(checkpoints_dir) / run_name
    if resume:
        data = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        env_cfg = EnvConfig.from_dict(data["env"])
        reward_cfg = RewardConfig.from_dict(data["reward"])
    elif run_dir.exists() and any(run_dir.iterdir()):
        raise FileExistsError(f"{run_dir} juz istnieje. Podaj inna nazwe (--name) albo --resume.")
    if ecfg.init_from and not resume:
        src = json.loads((Path(checkpoints_dir) / ecfg.init_from / "config.json").read_text(encoding="utf-8"))
        env_cfg = EnvConfig.from_dict(src["env"])  # start z cudzych wag = jego warunki gry
        reward_cfg = RewardConfig.from_dict(src["reward"])
    if env_cfg.episode_length <= 0:
        raise ValueError("Do treningu potrzebny jest skonczony episode_length.")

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

    # --- osobnik bazowy (krytyk i log_std tylko po to, by zapisany plik byl zwyklym ActorCritic) ---
    if resume:
        base = ActorCritic.load(run_dir / "model.pt", device)
    elif ecfg.init_from:
        base = ActorCritic.load(Path(checkpoints_dir) / ecfg.init_from / "best_model.pt", device)
    else:
        base = ActorCritic(D, list(ecfg.hidden)).to(device)
    if resume:
        ecfg.symmetric = bool(data["training"].get("symmetric", False))  # jak w istniejacym runie
    base.symmetric = ecfg.symmetric
    pop = Population(base, P, ecfg.symmetric, fast=True)
    sigma = torch.full((P,), ecfg.sigma_init, device=device)
    fit_sum = torch.zeros(P, device=device)   # suma ocen (dla sredniej)
    fit_n = torch.zeros(P, device=device)     # liczba ocen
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
    print(f"Urzadzenie: {device}" + (f" ({torch.cuda.get_device_name(device)})" if device.type == "cuda" else ""))
    print(f"Ewolucja: populacja {P}, elity {n_elite}, {ecfg.games_per_member} gier na osobnika "
          f"= {P * ecfg.games_per_member} gier na pokolenie, polityka symetryczna: "
          f"{'tak' if ecfg.symmetric else 'nie'}\n")

    if not resume and not ecfg.init_from and ecfg.imitation_steps > 0:
        print(f"Imitacja bota: {ecfg.imitation_steps} krokow uczenia nadzorowanego...")
        history = pretrain_from_bot(base, env_cfg, reward_cfg, device, ecfg.imitation_steps,
                                    lr=ecfg.imitation_lr, seed=ecfg.seed + 3)
        writer.update_results(imitation={"steps": ecfg.imitation_steps, "loss": history})
        pop = Population(base, P, ecfg.symmetric, fast=True)
        print()
    if not resume:
        # osobnik 0 = czysty start, reszta = start + mutacja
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
        print(f"[eval]  pokolenie {generation:>4} | osobnik {i:>3} | K/D vs losowi {vs_r['kd']:.2f} | "
              f"K/D vs bot {vs_h['kd']:.2f} (cel > 1.0) | self-play rozstrz. {sp['decisive_rate']:.2f}, w kacie {sp['corner_share']:.2f} | "
              f"wynik {score:.2f}"
              + ("  <- nowy best_model" if improved else ""), flush=True)

    bot = HeuristicPolicy(env_cfg).act
    t0 = time.time()
    last_gen = start_gen + ecfg.generations
    best = 0
    for g in range(start_gen, last_gen):
        t_gen = time.time()
        seed = ecfg.seed * 1000 + g
        kd_h = evaluate_population(pop, bot, env_cfg, reward_cfg, ecfg.games_per_member, device, seed)
        kd_r = evaluate_population(pop, RandomPolicy(seed).act, env_cfg, reward_cfg, ecfg.games_per_member,
                                   device, seed + 500)
        dec, corner = population_self_play(pop, env_cfg, reward_cfg, ecfg.games_per_member, device, seed + 900)
        kd = population_fitness(kd_r, kd_h, dec, corner)
        fit_sum += kd
        fit_n += 1
        fit = fit_sum / fit_n

        order = torch.argsort(fit, descending=True)
        elite, losers = order[:n_elite], order[n_elite:]
        best = int(elite[0])

        fl = fit.tolist()
        print(f"pok {g + 1:>4}/{last_gen} | {time.time() - t_gen:4.1f} s | wynik: max {float(kd.max()):.2f}, "
              f"srednio {float(kd.mean()):.2f} | K/D srednio: bot {float(kd_h.mean()):.2f}, "
              f"losowi {float(kd_r.mean()):.2f} | self-play rozstrz. {float(dec.mean()):.2f}, w kacie {float(corner.mean()):.2f} | najlepszy {fl[best]:.2f} "
              f"(ocen {int(fit_n[best])}) | elity srednio {float(fit[elite].mean()):.2f} | "
              f"sigma mediana {float(sigma.median()):.4f}", flush=True)
        if tb:
            tb.add_scalar("evo/fitness_max", float(kd.max()), g + 1)
            tb.add_scalar("evo/fitness_mean", float(kd.mean()), g + 1)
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

        # --- nastepne pokolenie: przegrani dostaja wagi losowych elit + mutacja ---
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
    print(f"\nGotowe w {(time.time() - t0) / 60:.1f} min. Najlepszy wynik: {best_score:.2f} (best_model.pt)")
    print(f"TensorBoard: tensorboard --logdir {Path(log_dir).resolve()}")
