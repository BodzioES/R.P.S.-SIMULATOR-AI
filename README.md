# RPS Simulator AI — Rock-Paper-Scissors Multi-Agent: PPO + Evolution

**Live demo:** https://rps-simulator.kuncrog.com/

![Stack](https://img.shields.io/badge/stack-FastAPI%20%7C%20React%20%7C%20PPO%20%7C%20Evolution-blue) ![Python](https://img.shields.io/badge/python-3.12-blue) ![Docker](https://img.shields.io/badge/docker-compose-blue)

---

## 1. Stack

| Layer | Technology | Version |
|---|---|---|
| Simulation | PyTorch tensors: thousands of games at once on the GPU, CUDA Graphs | 2.11 |
| Training | Own PPO and an evolution strategy (population of networks), fully on the GPU (bf16) | |
| API | FastAPI + Uvicorn (WebSocket sessions) | 0.141 / 0.52 |
| Frontend | React + Vite + Recharts | 18 / 5 / 2 |
| Deploy | Docker Compose + Nginx + GitHub Actions (tests → deploy) | |

---

## 2. How the simulation works

Three populations, **Rock, Paper and Scissors**, move freely on a square board. When agents touch,
they form a *cluster*. If a cluster holds exactly two types, the winning type converts the losers
(Rock → Scissors → Paper → Rock). A cluster with all three types is a stalemate. The total number
of agents never changes. A game ends when one type owns everyone, or as a draw after `episode_length` steps.

Agents are soft balls: two allies may sink into each other at most 35 % of the diameter, deeper
overlaps are pushed apart (`EnvConfig.ally_max_overlap`, see *Soft ally pushing* below). Enemies
are never pushed, because touching an enemy is a fight.

The whole simulation is a set of tensors of shape `(games, agents, ...)` (`app/env/core.py`).
Each step computes **one distance matrix per game**, and collisions, observations and rewards all
reuse it. The same code runs **thousands of games at once on the GPU** during training and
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

Evolved models since `rps-evo-5` also append a 4-number **persona** of the agent to its
observation (see *Agent persona* below), so agents in the same spot can still act differently.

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

### How a model is judged

In evaluation, one faction is played by the model and the other two by an opponent. **K/D** =
conversions made ÷ conversions suffered by model-controlled agents. Playing against an identical
copy gives K/D ≈ 1.0. It is measured against two opponents:

* **vs random**: an easy opponent. A good model should exploit it heavily (the bot gets ≈ 4–5 here).
* **vs the heuristic bot**: a competent opponent. **K/D > 1.0 means the model plays better than
  the hand-written strategy.** This is the real target.

The model also plays **self-play** games (all factions = the model), because that is what the
demo shows. `best_model.pt` is selected by `combined_score` (`app/ai/evaluate.py`):

```
score = K/D vs bot × min(1, K/D vs random / 2) × min(1, finished self-play games / 0.9)
                   × min(1, 0.2 / share of self-play time spent in corners)
```

* Only K/D vs the bot really counts. The other factors are floors that give nothing above them.
  Farming random players can't make up for weak play against the bot.
* *Finished self-play games* was added after `rps-evo-1`. It reached K/D ≈ 4 vs the bot but played
  so defensively that only 27 % of its self-play games ended. In the demo the last three groups
  chased each other along the walls forever.
* *Time in corners* (closer than 2 to two walls at once) was added after `rps-evo-2`. It spent
  51 % of the time in corners (the bot: 14 %) and ended 91 % of its games in the same quadrant.

A faction's *final share* is **not** a good skill metric. In RPS a faction that wipes out its prey
loses the only thing that kept its predator in check, and then usually loses the whole game
(the "RPS paradox"). Final share is only logged.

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

Two trainers share the simulation, the network and the evaluation:

```powershell
cd backend
# evolution, the path to the current model rps-evo-6 (100 generations each, ~20-27 min on an RTX 5090)
python run_evolution.py --name rps-evo-4 --init-from rps-2.6 --persona 0   # symmetric policy, from a PPO model
python run_evolution.py --name rps-evo-5 --init-from rps-evo-4             # + a persona per agent (default 4)
python run_evolution.py --name rps-evo-6 --init-from rps-evo-5 --ally-overlap 0.35   # + allies pushed apart
python run_evolution.py --name rps-evo-6 --resume --generations 50         # more generations
python run_evolution.py --name rps-evo-x                                   # imitate the bot first, then evolve

# PPO: imitate the bot, then fine-tune with PPO
python run_training.py --name rps-2.0                          # 32M game steps (~1B samples), ~25 min
python run_training.py --name rps-2.0-quick --steps 2000000    # quick end-to-end check (~1 min)
python run_training.py --name rps-2.0 --resume --steps 16000000   # continue training
python run_training.py --name rps-2.7 --steps 4000000 --opponent-mix 0 0 1   # PPO vs the bot only

tensorboard --logdir runs                                      # live charts (evo/*, eval/*, train/*)
python evaluate.py --name rps-evo-6                            # full statistics, see below
```

**Units.** A *game step* moves every agent of one game once. Every agent is one training sample,
so 32M game steps × 30 agents ≈ 1B samples.

### Step 1: imitate the bot (PPO and evolution)

Training starts with ~30 s of **imitation learning**. As plain supervised learning, the actor
learns to reproduce the heuristic bot's move for each observation (MSE). The network executes more
and more of the moves itself (0 → 70 %, DAgger-style), so it also learns what to do in situations
caused by its own mistakes. This alone gives **K/D ≈ 5.0 vs random and ≈ 1.1 vs the bot**. Every
pure-PPO run from scratch had plateaued at ≈ 0.6–0.9.

### Step 2a: PPO fine-tuning (did not help)

After imitation, the critic learns alone for 20 iterations, then PPO runs. The setup:

* a small learning rate (1e-4),
* a decaying **"leash" to the bot** (kickstarting: `w · |actor mean − bot move|²`, `w` 1 → 0),
* mixed opponents (`--opponent-mix`, default 20 % self-play / 20 % random / 60 % bot; the network
  only learns from its own moves).

The imitated model is evaluated first and becomes the first `best_model.pt`.

**Result:** in five runs (`rps-2.4` … `rps-2.8`), PPO always made the imitated policy *worse*.
That held even against bot-only opponents, and it held on the reward PPO itself optimizes (logged
per agent life as `reward/life`). The best PPO model is still the imitated starting point
(`rps-2.6`: K/D 1.14 vs the bot).

### Step 2b: evolution (the current model)

`app/ai/evolve.py` drops gradients and the reward function. It selects directly on the score:

1. **Population.** P = 32 copies of the actor are stored as stacked weights `W (P, out, in)`.
   All members are evaluated at once: one batched matrix product (`baddbmm`, bf16) per layer, over
   P × 48 games per opponent.
2. **Fitness = `combined_score`.** Each generation, every member plays the bot, random players and
   itself.
3. **Selection.** The best 25 % survive unchanged. The rest are replaced by copies of random elites
   plus Gaussian noise on the weights.
4. **Self-adaptive mutation.** Every member carries its own σ; a child gets
   `σ_parent · exp(0.2 · N(0, 1))`, clamped to [2e-3, 0.1].
5. **Noise control.** Elites are re-evaluated every generation and their fitness is the mean of
   all their evaluations. Otherwise the luckiest evaluation would win.
6. **Saving.** Every 5 generations the best member gets the full evaluation and is saved as
   `best_model.pt` when it beats the run's best. `population.pt` allows `--resume`.

**Board-symmetric policy** (`app/ai/symmetry.py`, on by default). With the corner penalty,
`rps-evo-3` still ended 65 % of its games in one quadrant. The network sees its position relative
to the walls, so it can learn a pattern tied to one place on the board. The square board has 8
symmetries (rotations by 90° and reflections). `symmetrize()` runs the actor on all 8 transformed
observations, maps each move back to the board frame and averages them (direction = mean,
speed = mean speed). The policy is then equivariant by construction: a rotated situation gives a
rotated move, and no corner can be preferred. Each transform is a signed permutation of the
57-number observation, applied with a single `gather`. The `symmetric` flag is stored in `model.pt`.

**Agent persona** (`--persona`, default 4; `app/ai/model.py`). In `rps-evo-4` the agents of one
faction collapse into a single ball while chasing (on average 6.4 allies stacked on every agent).
With one shared network, two agents in the same spot get the same observation and make the same
move, so once stacked they stay stacked forever. Now every agent index (0–29) has its own vector of
4 numbers appended to its observation. The network stays shared, but agents in the same situation
can act differently (flank, go straight, hang back). Each population member evolves its own
persona table together with the weights; nothing rewards spreading out directly, it survives only
if it raises the score. The first persona number is the *handedness*: it flips sign under mirror
reflections, so the symmetric policy can still have left- and right-flankers. A converted agent
keeps its persona. Starting from a model without a persona (`--init-from rps-evo-4`) the new inputs
get zero weights, so generation 0 plays exactly like the starting model. `evaluate.py` reports
**stacked allies** (allies whose centers are closer than one agent radius; lower = more spread out).

### Results

| Run | Method | K/D vs bot | won vs bot | K/D vs random | self-play finished | Problem |
|---|---|---|---|---|---|---|
| imitation only | supervised | ≈ 1.1 | – | ≈ 5.0 | – | |
| `rps-2.6` | imitation + PPO | 1.14 | 43 % | 4.44 | 100 % | PPO only made it worse |
| `rps-evo-1` | evolution | 4.20 | 96 % | 12.99 | **27 %** | endless chase in self-play |
| `rps-evo-2` | + finished games | 3.88 | 88 % | 11.04 | 95 % | **51 %** of time in corners, one quadrant |
| `rps-evo-3` | + corner penalty | 3.09 | 85 % | 4.85 | 90 % | 65 % of games end in one quadrant |
| `rps-evo-4` | + symmetric policy, from `rps-2.6` | 3.37 | 92 % | 5.27 | 91 % | allies stack (6.50) |
| `rps-evo-5` | + agent persona, from `rps-evo-4` | 3.23 | 92 % | 6.22 | 87 % | allies still stack (5.04) |
| **`rps-evo-6`** | + soft ally pushing (35 %), from `rps-evo-5` | **3.34** | **94 %** | 5.58 | **95 %** | – |

**Persona (`rps-evo-5`).** Measured with `evaluate.py` in the same conditions, stacked allies in
self-play dropped from 6.50 (`rps-evo-4`) to 5.04. Nothing rewarded that directly; evolution picked
it. K/D vs the bot stayed the same (3.23 vs 3.12 in the same run of `evaluate.py`), K/D vs random
rose from 4.64 to 6.22. The heuristic bot stacks too (4.88): a predator converts a whole touching
group in place, and agents may overlap, so the persona alone cannot remove the balls.

**Soft ally pushing** (`EnvConfig.ally_max_overlap`, `--ally-overlap`). Allies may sink into each
other at most this share of the diameter (0.35 = 35 %); deeper overlaps are pushed apart after every
move (3 relaxation passes, each agent moves by half of the excess overlap, capped so that a freshly
converted stack spreads over a few steps instead of jumping). Enemies are never pushed: touching one
is a fight. The default 1.0 means no pushing, so older models keep their physics; the value is
stored in `config.json` and the demo replays it. `evaluate.py` adds **touching allies** (centers
closer than one diameter), because stacking is ~0 by construction once pushing is on. `rps-evo-5`
dropped into the new physics without training: touching allies 7.16 → 2.24, K/D vs the bot
3.47 → 3.63, but only 78 % of self-play games finish (90 % before), so it needs retraining.

`rps-evo-6` (100 generations from `rps-evo-5` in the new physics, 27 min) is the best model so far
(`combined_score` 3.34 vs 3.12 for `rps-evo-4` and `rps-evo-5` in the same `evaluate.py`): K/D vs
the bot 3.34 and 94 % of games won, only 5 % of self-play games hit the time limit (13 % for
`rps-evo-5`), self-play games take 6.3 s instead of 7.7 s, and touching allies dropped to 2.07,
the same as the heuristic bot (2.10) in the same physics.

`python evaluate.py --name rps-evo-6` (game time = seconds at demo speed, 30 steps/s; bots play in
the model's physics; allies stacked / touching = per agent, see above):

```
Model vs random  : K/D  5.58 | win   1%, loss   0%, time limit  99% | win as ROCK   1%  PAPER   1%  SCISSORS   0% | game 13.2 s
Model vs bot     : K/D  3.34 | win  94%, loss   5%, time limit   0% | win as ROCK  94%  PAPER  94%  SCISSORS  94% | game  3.0 s
Bot vs random    : K/D  4.56 | win   0%, loss   0%, time limit 100% | win as ROCK   0%  PAPER   0%  SCISSORS   0% | game 13.3 s

Model self-play  : winner ROCK  32%  PAPER  32%  SCISSORS  31%  none (time limit)   5% | in corners 0.15 | allies stacked 0.26, touching 2.07 | game  6.3 s
Bot self-play    : winner ROCK  33%  PAPER  33%  SCISSORS  34%  none (time limit)   0% | in corners 0.09 | allies stacked 0.04, touching 2.10 | game  3.6 s
Random self-play : winner ROCK  10%  PAPER   9%  SCISSORS   9%  none (time limit)  73% | in corners 0.07 | allies stacked 0.00, touching 0.31 | game 12.4 s
```

Against random players nobody wins: random agents scatter over the whole board, and nobody can
catch the last ones in 400 steps. K/D is what counts there.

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

* **Fixed conditions.** Board 16×16, 10 agents per type, speed 0.5, vision 6, 400 steps per game,
  allies may overlap 35 % since `rps-evo-6` (`EnvConfig` in `app/config.py`, overridable with CLI
  flags). `--init-from` takes the conditions of the starting run, `--ally-overlap` can change them
  for the new run. `--resume` always continues with the conditions stored in the checkpoint.
* **Time limit.** The agent sees the remaining time in its observation, so the 400-step limit is
  part of the game and is treated as a normal episode end.

### Where models go and how the best one is chosen

Every training run gets its own folder, `backend/checkpoints/<name>/`:

| File | What |
|---|---|
| `config.json` | environment + reward config, hyperparameters, eval results (`best_score`, `best_vs_random`, `best_vs_heuristic`, `last_eval`, …); updated during training |
| `best_model.pt` | the snapshot with the **highest `combined_score`** seen during this run; the demo plays this one |
| `model.pt` | the latest snapshot |
| `train_state.pt` / `population.pt` | PPO model + optimizer / evolution population, for `--resume` (not committed) |

Every `--eval-every` game steps (PPO, default 2M) or generations (evolution, default 5) the
trainer plays 192 games vs random agents, 192 games vs the bot (the model plays each faction in
turn) and 128 self-play games, and computes the score. If it beats the run's best,
`best_model.pt` is overwritten. You can train as many runs as you like; they never overwrite
each other. The demo lists all valid runs, and the **newest** one is the default model.

What to watch in TensorBoard: `eval/vs_heuristic_kd` (target: above 1.0), `eval/vs_random_kd`,
`eval/score`, `eval/self_play_decisive_rate`, `eval/self_play_corner_share`; for evolution
`evo/fitness_max`, `evo/elite_avg_fitness`, `evo/sigma_median`; for PPO
`game/decisive_rate`, `game/mean_length`, `rollout/ep_rew_mean`, `train/approx_kl`,
`train/explained_variance` (how much of the returns the critic predicts; should be well above 0).

---

## 6. The demo

* **The demo always plays the exact training conditions.** The server rebuilds the environment
  only from the model's `config.json`. The observation builder is the same function used in
  training (`RPSBatch`). A checkpoint that does not match (format, observation version,
  observation size) is refused instead of silently misbehaving. The model plays deterministically
  (mean action), the same way it was evaluated.
* **Three ways to play:** Random, Bot (the heuristic) and AI, all on the same board, so you can
  compare them side by side.
* **Game time and speed.** At 1× the simulation runs at 30 steps/s, so a game lasts at most
  400 / 30 ≈ 13.3 s. The speed switch under the board (0.25× / 0.5× / 1× / 2×) changes only how
  often the server computes a step, per session, so the model plays exactly the same game. The
  stats panel shows the elapsed time and how long the game took to finish.
* **Smooth playback.** The browser redraws the board on every display frame and interpolates agent
  positions between consecutive server states, so the motion stays smooth even at 0.25× (7.5
  states/s). The cost is that the picture runs one step behind the server.
* **Every visitor gets their own session.** Each WebSocket connection runs its own game.
  Start / Stop / Reset only affect that browser tab. Commands go over the same WebSocket.
* **Server protection.** At most `RPS_MAX_SESSIONS` (default 30) concurrent sessions. Commands
  are whitelisted and rate-limited per session, and a session auto-pauses after 15 min without
  input. Nginx caps each IP at 4 WebSockets and 5 REST requests/s. Model inference and the
  simulation run in worker threads, so one session never blocks the others. The server only needs
  the CPU build of PyTorch, and one demo step takes ~3 ms.

### Why the demo is light on the CPU and the GPU

Watching one demo used to put a 16-core laptop CPU and its integrated GPU at ~90 %. Three causes,
three fixes (each one measured or visible in the Task Manager):

1. **PyTorch on one thread** (`app/sim/sessions.py`). PyTorch starts one thread per core by default.
   A demo step is tiny (one game, 30 agents) and comes every 33 ms, so the threads finish in a
   fraction of a millisecond and then *spin* waiting for the next job instead of sleeping. With
   steps every 33 ms they never fell asleep: one open demo took **~41 % of the whole CPU**. On one
   thread a step still takes only ~3 ms of the 33 ms available, and the demo takes **~1 %**.
   Training runs in its own process and keeps all cores and the GPU.
2. **The population chart refreshes 5×/s, not 30×/s** (`App.jsx`, `PopulationChart.jsx`). It is an
   SVG with three smoothed areas of up to 400 points, and it was rebuilt on every server state.
   Now it picks up the history every 200 ms and is memoized, so the 30 states/s do not touch it.
   The eye cannot tell the difference.
3. **Agents are pre-rendered sprites** (`Board.jsx`). The board is redrawn on every display frame
   (60–144/s) for the smooth interpolation, and every agent was drawn with a Gaussian `shadowBlur`
   glow and an emoji rendered as text, which is expensive on an integrated GPU. Now each of the
   3 agent types is drawn once into a small offscreen canvas and a frame only copies 30 sprites
   (`drawImage`). The sprites are rebuilt only when the agent size changes (another board), and a
   frame is skipped completely when nothing moved since the last one (paused, or the interpolation
   already reached the latest state). The picture looks the same.

Deploying a new model: train it, commit `backend/checkpoints/<name>/`, push. The newest valid
checkpoint becomes the default.

---

## 7. Roadmap

* **Faster self-play games.** Better since `rps-evo-6` (6.3 s, 5 % hit the time limit, was 7.5 s
  and 10 % for `rps-evo-4`), but still slower than the bot's 3.6 s.
* **Real cooperation.** The persona lets agents differ, and the soft pushing keeps them apart, but
  nothing yet shows deliberate encircling of prey. Next steps to try: a larger persona, or a small
  separate network per agent on top of the shared one.
* **v3: three separate networks (one per faction), trained against each other.** Questions to
  explore: what happens when one faction is smarter, and can a faction learn *not* to exterminate
  its prey (the RPS paradox)? This needs self-play against a pool of older opponents, because
  three learners chasing each other in a cyclic game easily become unstable. It would also bring
  a team reward (e.g. faction survival) on top of the individual one.
