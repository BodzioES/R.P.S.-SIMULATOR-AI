# RPS Simulator AI — Rock-Paper-Scissors Multi-Agent + PPO

**Live demo:** https://rps-simulator.kuncrog.com/

![Stack](https://img.shields.io/badge/stack-FastAPI%20%7C%20React%20%7C%20PPO-blue) ![Python](https://img.shields.io/badge/python-3.12-blue) ![Docker](https://img.shields.io/badge/docker-compose-blue)

---

## 1. Stack

| Layer | Technology | Version |
|---|---|---|
| Simulation | PyTorch tensors: thousands of games at once on the GPU, CUDA Graphs | 2.11 |
| RL | Own PPO implementation, fully on the GPU (bf16 mixed precision) | |
| API | FastAPI + Uvicorn (WebSocket sessions) | 0.141 / 0.52 |
| Frontend | React + Vite + Recharts | 18 / 5 / 2 |
| Deploy | Docker Compose + Nginx + GitHub Actions (tests → deploy) | |

---

## 2. How the simulation works

Three populations, **Rock, Paper and Scissors**, move freely on a square board. When agents touch,
they form a *cluster*. If a cluster holds exactly two types, the winning type converts the losers
(Rock → Scissors → Paper → Rock). A cluster with all three types is a stalemate. The total number
of agents never changes. A game ends when one type owns everyone, or as a draw after `episode_length` steps.

The whole simulation is a set of tensors of shape `(games, agents, ...)` (`app/env/core.py`).
Each step computes **one distance matrix per game**, and collisions, observations and rewards all
reuse it. The same code runs **G = 2048 games at once on the GPU** during training and
**one game on the CPU** in the demo, so the model always plays the exact simulation it learned in.

---

## 3. The AI

### One shared network, many agents (parameter sharing)

There is **one** neural network (PPO actor-critic: two MLPs 256×256, `app/ai/model.py`). It is called **separately for every
agent** with that agent's own local observation, and it returns that agent's move `(dx, dy)`.
Every agent gets **its own reward**, so the factions genuinely compete.

Observations are **relative**. A neighbour is described as *ally / prey / predator*, never as
rock/paper/scissors. The game is symmetric, so the same network is the right policy for every faction.
It also learns 3× faster, because every faction's experience trains the same weights.

Observation per agent (`obs_dim = 5·K + 17`, with K = 8 → 57 numbers, all in [-1, 1]):

| Part | Size |
|---|---|
| K nearest neighbours in vision radius: dx, dy, ally, prey, predator | 5·K |
| Distances to the 4 walls | 4 |
| Population shares: own, prey, predator | 3 |
| How many allies / prey / predators are in view | 3 |
| Radar to the nearest prey and the nearest predator (dx, dy, exists) | 6 |
| Episode time fraction | 1 |

### Reward design

| Signal | Value | Why |
|---|---|---|
| Converted an enemy | **+1** (shared within the attacking group) | the actual goal |
| Got converted | **−1** | teaches escaping |
| Potential-based shaping: `F = γ·Φ(s') − Φ(s)`, `Φ = −d(prey) + min(d(predator), 2.5)` (scaled by board size) | small | points toward prey, and away from a predator **only when it is close** (danger radius 2.5). It provably does not change the optimal policy (Ng et al., 1999), so it cannot be "farmed". |
| Near a wall / in a corner | −0.003 / −0.008 | no hiding in corners |
| Not moving (position stays near its ~20-step average) | −0.002 | no camping |
| Draw (time ran out) | −1 | games should get decided |

**Getting converted ends that agent's "life" for learning** (the GAE stops there). Otherwise the
network learns that being eaten is almost free, because a converted agent immediately joins the
stronger group and keeps scoring as its new team, so it never learns to run from predators. The
first full run without this rule fell to K/D ≈ 0.67, worse than random.

**Per-step penalties must stay tiny.** A conversion happens only a few times per 100 steps,
while a penalty is paid every step. With −0.02 for not moving, standing still for 100 steps cost
as much as the whole conversion game. The model learned *"keep moving at any price"*, ran into
predators and ended at K/D ≈ 0.6, worse than random, in three runs in a row. Under that reward the
heuristic bot (K/D ≈ 4.7 vs random) actually scored *lower* than the bad model. With penalties ÷10
the ranking is right again: bot > model 2.2 against the bot, and the bad model is last. This can be
checked offline by scoring fixed policies with the reward, before any training.

### Training opponents: self-play + bots

Pure self-play drifted. Measured on saved checkpoints, the model learned to run from predators
*all the time* (not only when they were close), spent 66 % of its time pressed against walls, and
got **worse** against every other opponent the longer it trained (K/D vs the bot 0.94 → 0.78).
It was adapting to its own copies instead of learning to play.

So every new game picks its opponents (`opponent_mix`, default 20 / 20 / 60 %):

| Game type | Who plays |
|---|---|
| Self-play | all three factions = the network |
| vs random | one random faction = the network, the other two move randomly |
| vs bot | one random faction = the network, the other two = the heuristic bot |

The network only learns from moves it made itself (bot moves are masked out of the PPO loss).
With 50 % self-play, a model that started from the imitated bot still drifted: within ~100
iterations it learned to beat its own copies and fell from K/D 1.14 to 0.66 against the bot.
Most games are therefore played against the bot, the opponent the model is supposed to beat.
The heuristic bot (`app/ai/bots.py`) is two rules: *chase the nearest prey; if a predator is
closer than 3, run from it.* It uses the same observation as the network, so it has no extra
information.

All values sit in roughly [−1, 1] per step, so no reward normalisation is needed.

*Lessons from v1:* hand-tuned bonuses (+2250 per win, +50 per conversion, "be near enemies")
dwarfed the real signal. Agents could farm points by circling enemies without fighting, and
reward clipping silently cut the win bonus. v1 also trained one centralised network for all 15
agents with one averaged reward, so nobody competed and the model only worked for one board size.

There is **no per-team "win" bonus**. When a game ends, every agent belongs to the winning type, so
the bonus would carry no information.

### How a model is judged: K/D vs random and vs the bot

In evaluation, one faction is played by the model and the other two by an opponent. **K/D** =
conversions made ÷ conversions suffered by model-controlled agents. Playing against an identical
copy gives K/D ≈ 1.0. It is measured against two opponents:

* **vs random**: an easy opponent. A good model should exploit it heavily (the bot gets ≈ 4–5 here).
* **vs the heuristic bot**: a competent opponent. **K/D > 1.0 means the model plays better than
  the hand-written strategy.** This is the real target.

`score = √(K/D vs random × K/D vs bot)`. The geometric mean means the model must be good against
both, not just one. `best_model.pt` is selected by this score.

A faction's *final share* is **not** a good skill metric. In RPS a faction that wipes out its prey
loses the only thing that kept its predator in check, and then usually loses the whole game
(the "RPS paradox"). A hand-written "chase prey, flee predators closer than 3" heuristic reaches
K/D ≈ 4 against random agents and still almost never wins. Final share is only logged.

---

## 4. Run locally

### Backend + frontend (dev)
```powershell
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128   # GPU (RTX 50xx needs cu128)
pip install -r backend\requirements-train.txt
cd backend
python -m pytest tests -q
uvicorn app.main:app --reload --port 8000
```
```powershell
cd frontend
npm ci
npm run dev        # http://localhost:5173
```

### Docker (prod build)
```powershell
docker compose up -d --build      # http://localhost:81
```

---

## 5. Training (GPU)

```powershell
cd backend
python run_training.py --name rps-2.0                          # 32M game steps (~1B samples), ~25 min on an RTX 5090
python run_training.py --name rps-2.0-quick --steps 2000000    # quick end-to-end check (~1 min)
python run_training.py --name rps-2.0 --resume --steps 16000000   # continue training
tensorboard --logdir runs                                      # live charts
python evaluate.py --name rps-2.0                              # K/D vs random, self-play stats
```

**Units.** A *game step* moves every agent of one game once. Every agent is one training sample,
so 32M game steps × 30 agents ≈ 1B samples.

### Step 0: imitate the bot, then improve with PPO

A training run first spends ~30 s on **imitation learning**: the actor learns, as plain supervised
learning, to reproduce the heuristic bot's move for each observation (MSE). The network executes
more and more of the moves itself (0 → 70 %, DAgger-style), so it also learns what to do in
situations caused by its own mistakes. On the RTX 5090 this alone gives **K/D ≈ 5.0 vs random and
≈ 1.1 vs the bot**. Every pure-PPO run from scratch had plateaued at ≈ 0.6–0.9.

After that, the critic learns alone for 20 iterations, so random advantages from a fresh critic
don't wreck the copied strategy. Then normal PPO tries to improve on the bot. The imitated model
is evaluated first and becomes the first `best_model.pt`, so a run can never end below that level.

During the first half of PPO a **"leash" to the bot (kickstarting)** stays on: the loss gets an
extra term `w · |actor mean − bot move|²`, with `w` going linearly from 1 to 0. The policy can still
change, but only where the reward clearly pays for it, not by accident in the first iterations.
Without it, a run fell from K/D 1.14 to 0.66 against the bot within ~100 iterations. The log shows
`od bota` (distance from the bot's moves) and its current weight. PPO also uses a small learning rate (1e-4) after imitation,
because it only fine-tunes a good strategy. For training from scratch
(`--imitation-steps 0`) use `--lr 5e-4`.
`--imitation-steps 0` starts from scratch.

### How the training runs on the GPU

Nothing goes back to the CPU during training except a few numbers for the logs.

1. **Batched simulation.** 1024 games × 30 agents = 30,720 agents are simulated as one tensor.
   There are no Python loops over games or agents. Collision clusters are found by squaring the
   adjacency matrix (5 matrix products) instead of a loop.
2. **CUDA Graphs.** One simulation step is ~200 tiny GPU kernels. Launching them one by one from
   Python cost ~6 ms on Windows, while the GPU needed only ~0.8 ms to compute them. The step is
   therefore recorded once as a CUDA Graph and replayed with a single launch. This is ~10× faster
   (~23M samples/s for the simulation alone).
3. **Own PPO (`app/ai/train.py`).** Rollout buffers, GAE and minibatch updates all live on the GPU.
   One iteration = 16 steps × 30,720 agents ≈ 0.5M samples, then 5 epochs × 8 minibatches.
   An earlier setting (2048 games × 32 steps ≈ 2M samples per iteration) gave only 40 gradient
   steps per 2M samples: the policy barely moved (approx_kl ≈ 0.003). Smaller iterations mean
   4× more network updates per sample.
   stable-baselines3 was dropped because it moves every step through NumPy on the CPU.
4. **bf16 autocast** on the tensor cores for the network (~1.7× faster updates). Log-probabilities
   and the PPO ratio stay in fp32.

Measured on an RTX 5090 Laptop: **~0.7M samples/s** end-to-end with the current settings (~2M/s with
the larger iterations, at the cost of far fewer updates). The old CPU + SB3 setup did ~15k/s.

* **Fixed conditions.** Board 16×16, 10 agents per type, speed 0.5, vision 6, 400 steps per game
  (`EnvConfig` in `app/config.py`, overridable with CLI flags). `--resume` always continues with
  the conditions stored in the checkpoint.
* **Time limit.** The agent sees the remaining time in its observation, so the 400-step limit is
  part of the game and is treated as a normal episode end.

### Where models go and how the best one is chosen

Every training run gets its own folder, `backend/checkpoints/<name>/`:

| File | What |
|---|---|
| `config.json` | environment + reward config, hyperparameters, eval results (`best_score`, `best_vs_random`, `best_vs_heuristic`, `last_eval`, …); updated during training |
| `best_model.pt` | the snapshot with the **highest score** (K/D vs random × vs bot) seen during this run; the demo plays this one |
| `model.pt` | the latest snapshot |
| `train_state.pt` | model + optimizer, for `--resume` |

Every `--eval-every` game steps (default 2M) the trainer plays 192 games vs random agents and
192 games vs the bot (the model plays each faction in turn) and computes the score. If it beats
the run's best,
`best_model.pt` is overwritten. You can train as many runs as you like; they never overwrite
each other. The demo lists all valid runs, and the **newest** one is the default model.

What to watch in TensorBoard: `eval/vs_heuristic_kd` (target: above 1.0), `eval/vs_random_kd`,
`eval/score`,
`game/decisive_rate`, `game/mean_length`, `rollout/ep_rew_mean`, `train/approx_kl`,
`train/explained_variance` (how much of the returns the critic predicts; should be well above 0).

---

## 6. The demo

* **The demo always plays the exact training conditions.** The server rebuilds the environment
  only from the model's `config.json`. The observation builder is the same function used in
  training (`RPSCore.observe`). A checkpoint that does not match (format, observation version,
  observation size) is refused instead of silently misbehaving. The model plays deterministically
  (mean action), the same way it was evaluated.
* **Three ways to play:** Random, Bot (the heuristic) and AI, all on the same board, so you can
  compare them side by side.
* **Every visitor gets their own session.** Each WebSocket connection runs its own game.
  Start / Stop / Reset only affect that browser tab. Commands go over the same WebSocket.
* **Server protection.** At most `RPS_MAX_SESSIONS` (default 30) concurrent sessions. Commands
  are whitelisted and rate-limited per session, and a session auto-pauses after 15 min without
  input. Nginx caps each IP at 4 WebSockets and 5 REST requests/s. Model inference and the
  simulation run in worker threads, so one session never blocks the others. The server only needs
  the CPU build of PyTorch, and one demo step takes ~2 ms.

Deploying a new model: train it, commit `backend/checkpoints/<name>/`, push. The newest valid
checkpoint becomes the default.

---

## 7. Roadmap

* **v3: three separate networks (one per faction), trained against each other.** Questions to
  explore: what happens when one faction is smarter, and can a faction learn *not* to exterminate
  its prey (the RPS paradox)? This needs self-play against a pool of older opponents, because
  three learners chasing each other in a cyclic game easily become unstable. It would also bring
  a team reward (e.g. faction survival) on top of the individual one.
