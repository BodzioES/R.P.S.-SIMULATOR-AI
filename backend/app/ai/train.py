"""Trening PPO w calosci na GPU (wspolna siec dla wszystkich agentow).

Petla jednej iteracji:
  1. rollout: n_steps krokow w n_games grach naraz. Kazdy agent to jedna probka,
     wiec iteracja daje n_steps * n_games * N probek. Symulacja, siec i bufory sa na GPU,
     nic nie wraca na CPU (poza statystykami raz na iteracje).
  2. GAE: przewagi (o ile akcja byla lepsza od oczekiwan krytyka), liczone wstecz po czasie.
  3. aktualizacja: n_epochs przejsc po probkach w n_minibatches porcjach,
     PPO-clip (polityka nie zmienia sie zbyt mocno naraz) + strata krytyka + entropia.

Jednostki:  krok gry = jedna klatka jednej gry;  probka = jeden agent w jednym kroku gry.

Mieszani przeciwnicy (opponent_mix): czesc gier to self-play (wszyscy graja siecia), a w reszcie
jedna losowa frakcja gra siecia, a dwie pozostale botem (losowym albo heurystycznym). Siec uczy sie
tylko z ruchow agentow, ktorymi sama sterowala. Sam self-play dryfowal: model dopasowywal sie do
wlasnych kopii i gral coraz gorzej przeciw komukolwiek innemu.

Start od nasladowania bota (imitation_steps): zanim ruszy PPO, aktor uczy sie kopiowac bota
heurystycznego (app/ai/imitation.py). Potem przez critic_warmup_iters iteracji uczy sie tylko krytyk,
zeby swiezy krytyk nie popsul dobrego aktora losowymi przewagami. Dalej zwykle PPO.

Koniec czasu (episode_length) jest traktowany jak zwykly koniec epizodu: agent widzi w obserwacji
ile czasu zostalo, wiec limit czasu jest czescia gry, a nie sztucznym ucieciem.
"""
import json
import math
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import torch

from ..config import CHECKPOINT_FORMAT, OBS_VERSION, EnvConfig, RewardConfig
from ..env.core import RPSBatch
from .bots import HeuristicPolicy
from .evaluate import combined_score, evaluate_self_play, evaluate_vs_heuristic, evaluate_vs_random
from .imitation import pretrain_from_bot
from .model import ActorCritic
from .policies import RandomPolicy


@dataclass
class TrainConfig:
    total_steps: int = 32_000_000      # kroki gry lacznie (32 mln * 30 agentow ~ 1 mld probek, ~25 min)
    # Mniejsze iteracje = wiecej aktualizacji sieci na te sama liczbe probek. Przy 2048 grach
    # x 32 krokach siec robila tylko 40 krokow uczenia na 2 mln probek i prawie sie nie zmieniala
    # (approx_kl ~0.003, std stalo w miejscu).
    n_games: int = 1024                # gry liczone naraz na GPU
    n_steps: int = 16                  # dlugosc rolloutu -> 16 * 1024 * 30 = 491 520 probek / iteracje
    n_minibatches: int = 8             # ~40-60k probek w minibatchu (tylko ruchy sieci)
    n_epochs: int = 5
    # Po imitacji PPO tylko dostraja dobra strategie, wiec male kroki. Przy 5e-4 polityka odplywala
    # od bota w ~100 iteracjach (approx_kl ~0.01 na iteracje). Trening od zera: --lr 5e-4.
    learning_rate: float = 1e-4
    lr_final_frac: float = 0.1         # lr maleje liniowo do 10% wartosci poczatkowej
    ent_coef: float = 0.005
    clip_range: float = 0.2
    gae_lambda: float = 0.95
    target_kl: float = 0.03            # przerwij epoki, gdy polityka zmienia sie za mocno
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    log_std_init: float = -0.5         # poczatkowy szum akcji: std ~0.6
    # self-play, losowi, bot. Przy 50% self-play model po imitacji uczyl sie bic wlasne kopie
    # i w ~100 iteracji spadal z K/D vs bot 1.14 do 0.66.
    opponent_mix: list = field(default_factory=lambda: [0.2, 0.2, 0.6])
    imitation_steps: int = 3000        # start od nasladowania bota (0 = start od zera)
    imitation_lr: float = 1e-3
    critic_warmup_iters: int = 20      # po imitacji: najpierw sam krytyk, aktor czeka
    # "smycz" do bota (kickstarting): kara za odchodzenie od ruchu bota, wygaszana liniowo do 0
    # w pierwszych kickstart_decay_frac treningu. Model zmienia strategie tylko, gdy nagroda
    # wyraznie na tym zyskuje, a nie przypadkiem w pierwszych iteracjach PPO.
    kickstart_coef: float = 1.0
    kickstart_decay_frac: float = 0.5
    hidden: list = field(default_factory=lambda: [256, 256])
    eval_every_steps: int = 2_000_000  # kroki gry miedzy ewaluacjami
    eval_games_per_type: int = 64
    log_every_iters: int = 20
    amp: bool = True                   # bf16 na rdzeniach tensorowych (tylko GPU), ~1.7x szybciej
    device: str = "auto"
    seed: int = 42

    @property
    def steps_per_iter(self):
        return self.n_steps * self.n_games


def agent_life_ended(game_done, converted):
    """(G, N): gdzie konczy sie 'zycie' agenta z punktu widzenia uczenia.

    Koniec gry konczy zycie wszystkich. Bycie przejetym konczy zycie tego agenta: dalej gra
    juz w innej druzynie, a jego przyszle zdobycze nie moga zrownowazyc kary -1 za przejecie.
    Inaczej siec uczy sie, ze dac sie zjesc jest prawie darmowe (bo zaraz dolacza do
    silniejszych) i nie uczy sie uciekac przed drapieznikiem.
    """
    return game_done[:, None] | converted


def compute_gae(rew, val, done, next_val, gamma, lam):
    """Generalized Advantage Estimation. Tensory (T, E); done[t] = 1, gdy krok t konczy zycie."""
    adv = torch.zeros_like(rew)
    last = torch.zeros_like(next_val)
    for t in reversed(range(rew.shape[0])):
        not_done = 1.0 - done[t]
        v_next = next_val if t == rew.shape[0] - 1 else val[t + 1]
        delta = rew[t] + gamma * v_next * not_done - val[t]
        last = delta + gamma * lam * not_done * last
        adv[t] = last
    return adv


def kickstart_weight(it: int, n_iters: int, coef: float, decay_frac: float) -> float:
    """Waga kary za odchodzenie od bota w iteracji `it`: coef na starcie, liniowo do 0."""
    if coef <= 0 or decay_frac <= 0:
        return 0.0
    return coef * max(0.0, 1.0 - it / (decay_frac * n_iters))


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class RunWriter:
    """Trzyma config.json aktualny przez caly trening (przerwany run tez da sie odpalic)."""

    def __init__(self, run_dir: Path, data: dict):
        self.path = run_dir / "config.json"
        self.data = data
        self.save()

    def update_results(self, **kwargs):
        self.data.setdefault("results", {}).update(kwargs)
        self.save()

    def save(self):
        self.path.write_text(json.dumps(self.data, indent=2, ensure_ascii=False), encoding="utf-8")


def _tensorboard(log_dir, run_name):
    try:
        from torch.utils.tensorboard import SummaryWriter
    except ImportError:  # tensorboard jest opcjonalny (np. w CI)
        return None
    return SummaryWriter(str(Path(log_dir) / run_name))


def train(run_name: str, env_cfg: EnvConfig = EnvConfig(), reward_cfg: RewardConfig = RewardConfig(),
          tcfg: TrainConfig = TrainConfig(), checkpoints_dir="checkpoints", log_dir="runs",
          resume: bool = False):
    run_dir = Path(checkpoints_dir) / run_name
    if resume:
        data = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        env_cfg = EnvConfig.from_dict(data["env"])         # przy wznowieniu zawsze warunki z checkpointu
        reward_cfg = RewardConfig.from_dict(data["reward"])
        tcfg.hidden = data["training"]["hidden"]
    elif run_dir.exists() and any(run_dir.iterdir()):
        raise FileExistsError(f"{run_dir} juz istnieje. Podaj inna nazwe (--name) albo --resume.")
    if env_cfg.episode_length <= 0:
        raise ValueError("Do treningu potrzebny jest skonczony episode_length.")

    device = torch.device("cuda" if tcfg.device == "auto" and torch.cuda.is_available()
                          else ("cpu" if tcfg.device == "auto" else tcfg.device))
    torch.manual_seed(tcfg.seed)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True

    G, N, T, D = tcfg.n_games, env_cfg.num_agents, tcfg.n_steps, env_cfg.obs_dim
    E = G * N                                   # liczba agentow liczonych naraz
    batch = T * E
    n_iters = max(1, math.ceil(tcfg.total_steps / tcfg.steps_per_iter))
    gamma, lam = reward_cfg.gamma, tcfg.gae_lambda

    run_dir.mkdir(parents=True, exist_ok=True)
    model = ActorCritic(D, tcfg.hidden, tcfg.log_std_init).to(device)
    optim = torch.optim.Adam(model.parameters(), lr=tcfg.learning_rate, eps=1e-5,
                             fused=device.type == "cuda")
    use_amp = tcfg.amp and device.type == "cuda"
    autocast = lambda: torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp)  # noqa: E731
    game_steps = 0
    if resume:
        state = torch.load(run_dir / "train_state.pt", map_location=device, weights_only=True)
        model.load_state_dict(state["model"])
        optim.load_state_dict(state["optim"])
        game_steps = state["game_steps"]
        data.setdefault("training_sessions", []).append(
            {"started": _now(), "extra_steps": tcfg.total_steps, "from_game_steps": game_steps})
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
            "training": {**asdict(tcfg), "device": str(device), "gamma": gamma},
            "results": {},
        })
    best_score = writer.data.get("results", {}).get("best_score", -1.0)
    tb = _tensorboard(log_dir, run_name)

    env = RPSBatch(env_cfg, reward_cfg, n_games=G, device=device, seed=tcfg.seed, auto_reset=True)

    # bufory rolloutu (na GPU)
    buf_obs = torch.zeros(T, E, D, device=device)
    buf_act = torch.zeros(T, E, 2, device=device)
    buf_logp = torch.zeros(T, E, device=device)
    buf_val = torch.zeros(T, E, device=device)
    buf_rew = torch.zeros(T, E, device=device)
    buf_done = torch.zeros(T, E, device=device)
    buf_learn = torch.zeros(T, E, dtype=torch.bool, device=device)  # czy agentem sterowala siec

    # przeciwnicy: tryb gry (0 = self-play, 1 = losowi, 2 = bot) i frakcja sieci, losowane przy starcie gry
    mix_cdf = torch.tensor(tcfg.opponent_mix, device=device, dtype=torch.float32).cumsum(0)
    mix_cdf = mix_cdf / mix_cdf[-1]
    opp_gen = torch.Generator(device=device)
    opp_gen.manual_seed(tcfg.seed + 1)
    random_bot, heuristic_bot = RandomPolicy(tcfg.seed + 2), HeuristicPolicy(env_cfg)

    def sample_opponents():
        u = torch.rand(G, generator=opp_gen, device=device)
        mode = (u[:, None] > mix_cdf[None, :-1]).sum(dim=1)
        faction = torch.randint(0, 3, (G,), generator=opp_gen, device=device)
        return mode, faction

    game_mode, game_faction = sample_opponents()

    # statystyki zbierane na GPU (odczyt raz na log, bez spowalniania petli)
    ep_ret = torch.zeros(E, device=device)
    life_ret = torch.zeros(E, device=device)  # nagroda w biezacym zyciu agenta (to optymalizuje PPO)
    # suma zwrotow, agentow, gier, rozstrzygnietych, dlugosci, przejec, suma zwrotow zyc, zakonczonych zyc
    stats = torch.zeros(8, device=device)

    print(f"Run: {run_dir.resolve()}")
    print(f"Urzadzenie: {device}" + (f" ({torch.cuda.get_device_name(device)})" if device.type == "cuda" else ""))
    print(f"Plansza {env_cfg.board_size:g}x{env_cfg.board_size:g}, {N} agentow/gre, {G} gier naraz "
          f"= {E:,} agentow liczonych rownolegle")
    print(f"Trening: {n_iters:,} iteracji x {batch:,} probek = {n_iters * tcfg.steps_per_iter:,} krokow gry "
          f"({n_iters * batch:,} probek)\n")

    def evaluate():
        nonlocal best_score
        model.eval()
        act = lambda obs: model.act(obs, deterministic=True)  # noqa: E731 - demo gra deterministycznie
        n = tcfg.eval_games_per_type
        vs_r = evaluate_vs_random(act, env_cfg, reward_cfg, n, device)
        vs_h = evaluate_vs_heuristic(act, env_cfg, reward_cfg, n, device)
        sp = evaluate_self_play(act, env_cfg, reward_cfg, 2 * n, device)
        model.train()
        score = combined_score(vs_r["kd"], vs_h["kd"], sp["decisive_rate"], sp["corner_share"])
        model.save(run_dir / "model.pt")
        torch.save({"model": model.state_dict(), "optim": optim.state_dict(), "game_steps": game_steps},
                   run_dir / "train_state.pt")
        improved = score > best_score
        if improved:
            best_score = score
            model.save(run_dir / "best_model.pt")
            writer.update_results(best_score=score, best_at_game_steps=game_steps, best_vs_random=vs_r,
                                  best_vs_heuristic=vs_h, best_self_play=sp)
        writer.update_results(last_eval={"game_steps": game_steps, "score": score, "vs_random": vs_r,
                                         "vs_heuristic": vs_h, "self_play": sp},
                              game_steps=game_steps, updated=_now())
        if tb:
            tb.add_scalar("eval/score", score, game_steps)
            for prefix, res in (("vs_random", vs_r), ("vs_heuristic", vs_h), ("self_play", sp)):
                for k, v in res.items():
                    tb.add_scalar(f"eval/{prefix}_{k}", v, game_steps)
        print(f"[eval] {game_steps:>13,} krokow gry | K/D vs losowi {vs_r['kd']:.2f} | K/D vs bot {vs_h['kd']:.2f} "
              f"(cel > 1.0) | wynik {score:.2f} | self-play: rozstrzygniete {sp['decisive_rate']:.2f}, "
              f"dlugosc {sp['mean_length']:.0f}{'  <- nowy najlepszy' if improved else ''}", flush=True)

    if not resume and tcfg.imitation_steps > 0:
        print(f"Imitacja bota: {tcfg.imitation_steps} krokow uczenia nadzorowanego...")
        history = pretrain_from_bot(model, env_cfg, reward_cfg, device, tcfg.imitation_steps,
                                    n_games=G, lr=tcfg.imitation_lr, seed=tcfg.seed + 3, autocast=autocast)
        writer.update_results(imitation={"steps": tcfg.imitation_steps, "loss": history})
        evaluate()  # punkt startowy: model po imitacji (zwykle ~ poziom bota) staje sie pierwszym best_model
        print()
    warmup_iters = tcfg.critic_warmup_iters if not resume and tcfg.imitation_steps > 0 else 0

    t0, t_log, steps_log = time.time(), time.time(), game_steps
    next_eval = game_steps + tcfg.eval_every_steps
    evaluated_at = -1
    lr0, lr_min = tcfg.learning_rate, tcfg.learning_rate * tcfg.lr_final_frac

    for it in range(n_iters):
        lr = lr_min + (lr0 - lr_min) * (1 - it / n_iters)
        for group in optim.param_groups:
            group["lr"] = lr

        # ---- 1. rollout ----
        with torch.no_grad():
            for t in range(T):
                obs3 = env.observe()
                obs = obs3.reshape(E, D)
                buf_obs[t] = obs
                with autocast():
                    dist = model.dist(obs)
                    buf_val[t] = model.value(obs)
                action = dist.sample()
                buf_act[t] = action
                buf_logp[t] = dist.log_prob(action).sum(-1)

                is_model = (game_mode[:, None] == 0) | (env.types == game_faction[:, None])  # (G, N)
                bot = torch.where((game_mode == 1)[:, None, None], random_bot.act(obs3), heuristic_bot.act(obs3))
                env_action = torch.where(is_model[..., None], action.view(G, N, 2), bot)
                learn = is_model.reshape(E)
                buf_learn[t] = learn

                rew, term, trunc, info = env.step(env_action)
                done = term | trunc
                done_e = done.repeat_interleave(N)
                buf_rew[t] = rew.reshape(E)
                buf_done[t] = agent_life_ended(done, info["converted"]).reshape(E).float()

                ep_ret += buf_rew[t] * learn
                life_ret += buf_rew[t] * learn
                life_end = (buf_done[t] > 0) & learn
                stats += torch.stack([
                    (ep_ret * done_e).sum(), (done_e & learn).sum().float(), done.sum().float(), term.sum().float(),
                    (info["length"] * done).sum().float(), (info["episode_conversions"] * done).sum().float(),
                    (life_ret * life_end).sum(), life_end.sum().float(),
                ])
                ep_ret *= ~done_e
                life_ret *= buf_done[t] == 0
                new_mode, new_faction = sample_opponents()  # nowe gry dostaja nowych przeciwnikow
                game_mode = torch.where(done, new_mode, game_mode)
                game_faction = torch.where(done, new_faction, game_faction)

            # ---- 2. GAE ----
            with autocast():
                next_val = model.value(env.observe().reshape(E, D))
            adv = compute_gae(buf_rew, buf_val, buf_done, next_val, gamma, lam)
            ret = adv + buf_val

        # ---- 3. aktualizacja PPO ----
        b_obs, b_act, b_logp = buf_obs.reshape(batch, D), buf_act.reshape(batch, 2), buf_logp.reshape(batch)
        b_adv, b_ret = adv.reshape(batch), ret.reshape(batch)
        valid = buf_learn.reshape(batch).nonzero().squeeze(1)  # tylko ruchy wykonane przez siec
        with torch.no_grad():
            # explained variance: ile zmiennosci zwrotow tlumaczy krytyk (1 = idealnie, <=0 = nic)
            v_ret, v_val = b_ret[valid], buf_val.reshape(batch)[valid]
            explained_var = 1 - (v_ret - v_val).var() / v_ret.var().clamp(min=1e-8)
        mb_size = max(1, len(valid) // tcfg.n_minibatches)
        kl_sum = torch.zeros((), device=device)
        losses = torch.zeros(5, device=device)  # pg, value, entropia, clipfrac, odleglosc od bota
        ks_w = kickstart_weight(it, n_iters, tcfg.kickstart_coef, tcfg.kickstart_decay_frac)
        n_mb = 0
        for epoch in range(tcfg.n_epochs):
            perm = valid[torch.randperm(len(valid), device=device)]
            kl_epoch = torch.zeros((), device=device)
            for start in range(0, mb_size * tcfg.n_minibatches, mb_size):
                idx = perm[start:start + mb_size]
                with autocast():
                    dist = model.dist(b_obs[idx])
                    value = model.value(b_obs[idx])
                logp = dist.log_prob(b_act[idx]).sum(-1)
                log_ratio = logp - b_logp[idx]
                ratio = log_ratio.exp()
                a = b_adv[idx]
                a = (a - a.mean()) / (a.std() + 1e-8)
                pg_loss = torch.max(-a * ratio, -a * ratio.clamp(1 - tcfg.clip_range, 1 + tcfg.clip_range)).mean()
                v_loss = 0.5 * (value - b_ret[idx]).pow(2).mean()
                entropy = dist.entropy().sum(-1).mean()
                bot_gap = (dist.mean - heuristic_bot.act(b_obs[idx])).pow(2).sum(-1).mean()
                if it < warmup_iters:
                    loss = tcfg.vf_coef * v_loss  # rozgrzewka: aktor (po imitacji) czeka na krytyka
                else:
                    loss = pg_loss + tcfg.vf_coef * v_loss - tcfg.ent_coef * entropy + ks_w * bot_gap

                optim.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg.max_grad_norm)
                optim.step()

                with torch.no_grad():
                    kl = ((ratio - 1) - log_ratio).mean()
                    kl_epoch += kl
                    kl_sum += kl
                    losses += torch.stack([pg_loss, v_loss, entropy,
                                           ((ratio - 1).abs() > tcfg.clip_range).float().mean(), bot_gap])
                n_mb += 1
            if tcfg.target_kl and float(kl_epoch) / tcfg.n_minibatches > tcfg.target_kl:
                break  # jedna synchronizacja na epoke
        game_steps += tcfg.steps_per_iter

        # ---- logi ----
        if (it + 1) % tcfg.log_every_iters == 0 or it == n_iters - 1:
            s = stats.tolist()
            l = (losses / n_mb).tolist()
            now = time.time()
            sps = (game_steps - steps_log) / (now - t_log)
            t_log, steps_log = now, game_steps
            games = max(s[2], 1)
            row = {
                "rollout/ep_rew_mean": s[0] / max(s[1], 1),
                "rollout/life_rew_mean": s[6] / max(s[7], 1),
                "game/decisive_rate": s[3] / games,
                "game/mean_length": s[4] / games,
                "game/conversions": s[5] / games,
                "train/policy_loss": l[0], "train/value_loss": l[1], "train/entropy": l[2],
                "train/clip_fraction": l[3], "train/approx_kl": float(kl_sum) / n_mb,
                "train/explained_variance": float(explained_var),
                "train/bot_gap": l[4], "train/kickstart_weight": ks_w,
                "train/learning_rate": lr, "train/action_std": float(model.log_std.detach().exp().mean()),
                "time/samples_per_sec": sps * N,
            }
            if tb:
                for k, v in row.items():
                    tb.add_scalar(k, v, game_steps)
            print(f"it {it + 1:>5}/{n_iters} | {game_steps:>13,} krokow gry | {sps * N / 1e6:5.1f} mln probek/s | "
                  f"nagroda/agent {row['rollout/ep_rew_mean']:7.2f} | nagroda/zycie {row['rollout/life_rew_mean']:6.2f} "
                  f"| rozstrzygniete {row['game/decisive_rate']:.2f} "
                  f"| dlugosc {row['game/mean_length']:5.0f} | kl {row['train/approx_kl']:.4f} "
                  f"| std {row['train/action_std']:.2f} | krytyk: ev {row['train/explained_variance']:+.2f}, "
                  f"loss {row['train/value_loss']:.3f} | od bota {l[4]:.3f} (waga {ks_w:.2f})", flush=True)
            stats.zero_()

        if game_steps >= next_eval:
            next_eval += tcfg.eval_every_steps
            evaluate()
            evaluated_at = game_steps

    if evaluated_at != game_steps:
        evaluate()  # koncowa ewaluacja + zapis model.pt / train_state.pt
    writer.update_results(finished=_now())
    if tb:
        tb.close()
    mins = (time.time() - t0) / 60
    print(f"\nGotowe w {mins:.1f} min. Checkpoint: {run_dir.resolve()}")
    print(f"Najlepszy wynik: {best_score:.2f} (best_model.pt, uzywany przez demo)")
    print(f"TensorBoard: tensorboard --logdir {Path(log_dir).resolve()}")
    return model
