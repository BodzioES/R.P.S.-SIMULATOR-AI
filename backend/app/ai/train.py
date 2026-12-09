"""PPO training entirely on the GPU (one network shared by all agents).

One iteration:
  1. rollout: n_steps steps in n_games games at once. Every agent is one sample, so an iteration
     gives n_steps * n_games * N samples. Simulation, network and buffers live on the GPU; nothing
     goes back to the CPU (except statistics once per iteration).
  2. GAE: advantages (how much better an action was than the critic expected), computed backwards in time.
  3. update: n_epochs passes over the samples in n_minibatches chunks,
     PPO-clip (the policy does not change too much at once) + critic loss + entropy.

Units:  game step = one frame of one game;  sample = one agent in one game step.

Mixed opponents (opponent_mix): some games are self-play (everyone plays the network); in the rest
one random faction plays the network and the other two a bot (random or heuristic). The network only
learns from the moves of agents it controlled. Pure self-play drifted: the model adapted to its own
copies and played worse and worse against anyone else.

Start from imitating the bot (imitation_steps): before PPO starts, the actor learns to copy the
heuristic bot (app/ai/imitation.py). Then for critic_warmup_iters iterations only the critic learns,
so that a fresh critic does not spoil a good actor with random advantages. Then plain PPO.

The time limit (episode_length) is treated as a regular episode end: the agent sees in its
observation how much time is left, so the limit is part of the game, not an artificial cut-off.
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
    total_steps: int = 32_000_000      # total game steps (32M * 30 agents ~ 1B samples, ~25 min)
    # Smaller iterations = more network updates for the same number of samples. With 2048 games
    # x 32 steps the network made only 40 updates per 2M samples and barely changed
    # (approx_kl ~0.003, std did not move).
    n_games: int = 1024                # games simulated at once on the GPU
    n_steps: int = 16                  # rollout length -> 16 * 1024 * 30 = 491,520 samples / iteration
    n_minibatches: int = 8             # ~40-60k samples per minibatch (network moves only)
    n_epochs: int = 5
    # After imitation PPO only fine-tunes a good strategy, so small steps. With 5e-4 the policy drifted
    # away from the bot within ~100 iterations (approx_kl ~0.01 per iteration). From scratch: --lr 5e-4.
    learning_rate: float = 1e-4
    lr_final_frac: float = 0.1         # lr decays linearly to 10% of the initial value
    ent_coef: float = 0.005
    clip_range: float = 0.2
    gae_lambda: float = 0.95
    target_kl: float = 0.03            # stop the epochs when the policy changes too much
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    log_std_init: float = -0.5         # initial action noise: std ~0.6
    # self-play, random, bot. With 50% self-play the imitated model learned to beat its own copies
    # and within ~100 iterations fell from K/D vs bot 1.14 to 0.66.
    opponent_mix: list = field(default_factory=lambda: [0.2, 0.2, 0.6])
    imitation_steps: int = 3000        # start by imitating the bot (0 = from scratch)
    imitation_lr: float = 1e-3
    critic_warmup_iters: int = 20      # after imitation: the critic learns first, the actor waits
    # "leash" to the bot (kickstarting): a penalty for deviating from the bot's move, decayed linearly
    # to 0 over the first kickstart_decay_frac of training. The model changes its strategy only when
    # the reward clearly gains from it, not by accident in the first PPO iterations.
    kickstart_coef: float = 1.0
    kickstart_decay_frac: float = 0.5
    hidden: list = field(default_factory=lambda: [256, 256])
    eval_every_steps: int = 2_000_000  # game steps between evaluations
    eval_games_per_type: int = 64
    log_every_iters: int = 20
    amp: bool = True                   # bf16 on tensor cores (GPU only), ~1.7x faster
    device: str = "auto"
    seed: int = 42

    @property
    def steps_per_iter(self):
        return self.n_steps * self.n_games


def agent_life_ended(game_done, converted):
    """(G, N): where an agent's 'life' ends from the learning point of view.

    The end of the game ends everyone's life. Being converted ends that agent's life: it keeps
    playing for another team, and its future gains must not offset the -1 penalty for the conversion.
    Otherwise the network learns that being eaten is almost free (it joins the stronger side right
    away) and never learns to flee from predators.
    """
    return game_done[:, None] | converted


def compute_gae(rew, val, done, next_val, gamma, lam):
    """Generalized Advantage Estimation. Tensors (T, E); done[t] = 1 when step t ends a life."""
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
    """Weight of the deviation-from-bot penalty at iteration `it`: coef at the start, linearly to 0."""
    if coef <= 0 or decay_frac <= 0:
        return 0.0
    return coef * max(0.0, 1.0 - it / (decay_frac * n_iters))


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class RunWriter:
    """Keeps config.json up to date during training (an interrupted run can still be played)."""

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
    except ImportError:  # tensorboard is optional (e.g. in CI)
        return None
    return SummaryWriter(str(Path(log_dir) / run_name))


def train(run_name: str, env_cfg: EnvConfig = EnvConfig(), reward_cfg: RewardConfig = RewardConfig(),
          tcfg: TrainConfig = TrainConfig(), checkpoints_dir="checkpoints", log_dir="runs",
          resume: bool = False):
    run_dir = Path(checkpoints_dir) / run_name
    if resume:
        data = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        env_cfg = EnvConfig.from_dict(data["env"])         # on resume, always the checkpoint's conditions
        reward_cfg = RewardConfig.from_dict(data["reward"])
        tcfg.hidden = data["training"]["hidden"]
    elif run_dir.exists() and any(run_dir.iterdir()):
        raise FileExistsError(f"{run_dir} already exists. Pick another --name or use --resume.")
    if env_cfg.episode_length <= 0:
        raise ValueError("Training needs a finite episode_length.")

    device = torch.device("cuda" if tcfg.device == "auto" and torch.cuda.is_available()
                          else ("cpu" if tcfg.device == "auto" else tcfg.device))
    torch.manual_seed(tcfg.seed)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True

    G, N, T, D = tcfg.n_games, env_cfg.num_agents, tcfg.n_steps, env_cfg.obs_dim
    E = G * N                                   # number of agents simulated at once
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

    # rollout buffers (on the GPU)
    buf_obs = torch.zeros(T, E, D, device=device)
    buf_act = torch.zeros(T, E, 2, device=device)
    buf_logp = torch.zeros(T, E, device=device)
    buf_val = torch.zeros(T, E, device=device)
    buf_rew = torch.zeros(T, E, device=device)
    buf_done = torch.zeros(T, E, device=device)
    buf_learn = torch.zeros(T, E, dtype=torch.bool, device=device)  # whether the network controlled the agent

    # opponents: game mode (0 = self-play, 1 = random, 2 = bot) and the network's faction, drawn when a game starts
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

    # statistics accumulated on the GPU (read once per log line, without slowing the loop)
    ep_ret = torch.zeros(E, device=device)
    life_ret = torch.zeros(E, device=device)  # reward in the agent's current life (what PPO optimizes)
    # sum of returns, agents, games, finished games, lengths, conversions, sum of life returns, ended lives
    stats = torch.zeros(8, device=device)

    print(f"Run: {run_dir.resolve()}")
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(device)})" if device.type == "cuda" else ""))
    print(f"Board {env_cfg.board_size:g}x{env_cfg.board_size:g}, {N} agents/game, {G} games at once "
          f"= {E:,} agents in parallel")
    print(f"Training: {n_iters:,} iterations x {batch:,} samples = {n_iters * tcfg.steps_per_iter:,} game steps "
          f"({n_iters * batch:,} samples)\n")

    def evaluate():
        nonlocal best_score
        model.eval()
        act = lambda obs: model.act(obs, deterministic=True)  # noqa: E731 - the demo plays deterministically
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
        print(f"[eval] {game_steps:>13,} game steps | K/D vs random {vs_r['kd']:.2f} | K/D vs bot {vs_h['kd']:.2f} "
              f"(target > 1.0) | score {score:.2f} | self-play: finished {sp['decisive_rate']:.2f}, "
              f"length {sp['mean_length']:.0f}{'  <- new best' if improved else ''}", flush=True)

    if not resume and tcfg.imitation_steps > 0:
        print(f"Imitating the bot: {tcfg.imitation_steps} supervised steps...")
        history = pretrain_from_bot(model, env_cfg, reward_cfg, device, tcfg.imitation_steps,
                                    n_games=G, lr=tcfg.imitation_lr, seed=tcfg.seed + 3, autocast=autocast)
        writer.update_results(imitation={"steps": tcfg.imitation_steps, "loss": history})
        evaluate()  # starting point: the imitated model (usually ~ bot level) becomes the first best_model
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
                new_mode, new_faction = sample_opponents()  # new games get new opponents
                game_mode = torch.where(done, new_mode, game_mode)
                game_faction = torch.where(done, new_faction, game_faction)

            # ---- 2. GAE ----
            with autocast():
                next_val = model.value(env.observe().reshape(E, D))
            adv = compute_gae(buf_rew, buf_val, buf_done, next_val, gamma, lam)
            ret = adv + buf_val

        # ---- 3. PPO update ----
        b_obs, b_act, b_logp = buf_obs.reshape(batch, D), buf_act.reshape(batch, 2), buf_logp.reshape(batch)
        b_adv, b_ret = adv.reshape(batch), ret.reshape(batch)
        valid = buf_learn.reshape(batch).nonzero().squeeze(1)  # only moves made by the network
        with torch.no_grad():
            # explained variance: how much of the return variance the critic explains (1 = all, <=0 = none)
            v_ret, v_val = b_ret[valid], buf_val.reshape(batch)[valid]
            explained_var = 1 - (v_ret - v_val).var() / v_ret.var().clamp(min=1e-8)
        mb_size = max(1, len(valid) // tcfg.n_minibatches)
        kl_sum = torch.zeros((), device=device)
        losses = torch.zeros(5, device=device)  # pg, value, entropy, clipfrac, distance from bot
        ks_w = kickstart_weight(it, n_iters, tcfg.kickstart_coef, tcfg.kickstart_decay_frac)
        n_mb = 0
        for _ in range(tcfg.n_epochs):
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
                    loss = tcfg.vf_coef * v_loss  # warm-up: the (imitated) actor waits for the critic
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
                break  # one synchronization per epoch
        game_steps += tcfg.steps_per_iter

        # ---- logs ----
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
            print(f"it {it + 1:>5}/{n_iters} | {game_steps:>13,} game steps | {sps * N / 1e6:5.1f}M samples/s | "
                  f"reward/agent {row['rollout/ep_rew_mean']:7.2f} | reward/life {row['rollout/life_rew_mean']:6.2f} "
                  f"| finished {row['game/decisive_rate']:.2f} "
                  f"| length {row['game/mean_length']:5.0f} | kl {row['train/approx_kl']:.4f} "
                  f"| std {row['train/action_std']:.2f} | critic: ev {row['train/explained_variance']:+.2f}, "
                  f"loss {row['train/value_loss']:.3f} | bot gap {l[4]:.3f} (weight {ks_w:.2f})", flush=True)
            stats.zero_()

        if game_steps >= next_eval:
            next_eval += tcfg.eval_every_steps
            evaluate()
            evaluated_at = game_steps

    if evaluated_at != game_steps:
        evaluate()  # final evaluation + save model.pt / train_state.pt
    writer.update_results(finished=_now())
    if tb:
        tb.close()
    mins = (time.time() - t0) / 60
    print(f"\nDone in {mins:.1f} min. Checkpoint: {run_dir.resolve()}")
    print(f"Best score: {best_score:.2f} (best_model.pt, played by the demo)")
    print(f"TensorBoard: tensorboard --logdir {Path(log_dir).resolve()}")
    return model
