"""RPS simulation engine in PyTorch: many games at once, on the CPU or the GPU.

The state of G independent games with N agents each is a set of tensors:
    pos   (G, N, 2)  positions
    types (G, N)     0 = ROCK, 1 = PAPER, 2 = SCISSORS
Every operation runs on the whole batch (no loops over games or agents), so on the GPU
thousands of games take about as long as one. The same class is used for training
(G = thousands, device="cuda") and for the demo (G = 1, device="cpu"), so the model always plays
exactly the simulation it learned in.

CUDA Graphs: one step is ~200 small GPU operations. Launching each separately costs more than
the computation itself, so on the GPU the step is "recorded" once and then replayed with a single
call. That is why the whole state lives in fixed buffers updated in place (copy_), and the results
of step()/observe() are overwritten by the next step (consume or copy them).

Allies (same faction) may overlap at most ally_max_overlap of the diameter; deeper overlaps are
pushed apart after every move (_push_allies). Enemies are not pushed: touching an enemy is a fight.

`a` beats `b`  <=>  (a - b) % 3 == 1.
Relation of another agent to me: (their_type - my_type) % 3
    0 -> ally, 1 -> predator (beats me), 2 -> prey (I beat it).
"""
from types import SimpleNamespace

import torch

from ..config import EnvConfig, RewardConfig

TYPE_NAMES = ("ROCK", "PAPER", "SCISSORS")
REL_ALLY, REL_PREDATOR, REL_PREY = 0, 1, 2


def beats(a, b):
    return (torch.as_tensor(a) - torch.as_tensor(b)) % 3 == 1


class RPSBatch:
    def __init__(self, env_cfg: EnvConfig = EnvConfig(), reward_cfg: RewardConfig = RewardConfig(),
                 n_games: int = 1, device="cpu", seed=None, auto_reset: bool = False,
                 cuda_graph: bool | None = None):
        """auto_reset: finished games restart immediately inside step() (training).
        cuda_graph: record the step as a CUDA graph (on by default on the GPU)."""
        self.cfg, self.rcfg = env_cfg, reward_cfg
        self.G, self.N = n_games, env_cfg.num_agents
        self.device = torch.device(device)
        self.auto_reset = auto_reset
        self.lo = env_cfg.agent_radius
        self.hi = env_cfg.board_size - env_cfg.agent_radius

        self.gen = torch.Generator(device=self.device)
        if seed is None:
            self.gen.seed()
        else:
            self.gen.manual_seed(seed)

        G, N, dev = self.G, self.N, self.device
        self._eye = torch.eye(N, dtype=torch.bool, device=dev)
        self._arange = torch.arange(N, device=dev)
        self._arange3 = torch.arange(3, device=dev)
        self._inf = torch.full((), float("inf"), device=dev)
        self._base_types = torch.arange(3, device=dev).repeat_interleave(env_cfg.agents_per_type)
        # pushing allies: minimal distance between centers, and a fixed direction for agents standing
        # in exactly the same point (antisymmetric: i is pushed one way, j the opposite way)
        self._ally_min_dist = 2 * env_cfg.agent_radius * (1.0 - env_cfg.ally_max_overlap)
        i, j = torch.meshgrid(self._arange, self._arange, indexing="ij")
        angle = (torch.minimum(i, j) * N + torch.maximum(i, j)).float() * 2.399963  # golden angle
        sign = torch.where(i < j, -1.0, 1.0)[..., None]
        self._tie_dir = torch.stack([angle.cos(), angle.sin()], dim=-1) * sign  # (N, N, 2), j -> i

        # --- state (fixed buffers, only updated in place) ---
        self.pos = torch.zeros(G, N, 2, device=dev)
        self.types = self._base_types.expand(G, N).clone()
        self.steps = torch.zeros(G, dtype=torch.long, device=dev)
        self.total_conversions = torch.zeros(G, dtype=torch.long, device=dev)
        self.done = torch.zeros(G, dtype=torch.bool, device=dev)
        self.winner = torch.full((G,), -1, dtype=torch.long, device=dev)
        self._ema = torch.zeros(G, N, 2, device=dev)
        self._phi = torch.zeros(G, N, device=dev)
        self._obs = torch.zeros(G, N, env_cfg.obs_dim, device=dev)

        self._graph = None
        self._use_graph = (self.device.type == "cuda") if cuda_graph is None else cuda_graph
        self.reset()

    # ------------------------------------------------------------------ API

    def reset(self, mask=None):
        """New games where mask (G,) == True (all by default)."""
        if mask is None:
            mask = torch.ones(self.G, dtype=torch.bool, device=self.device)
        new_pos = self._random_positions(self.gen)
        self._apply_reset(mask, new_pos)
        geo = self._geometry(self.pos, self.types)
        self._phi.copy_(self._potential(geo))
        self._obs.copy_(self._build_obs(self.pos, self.types, self.steps, geo))
        return self._obs

    def set_state(self, pos, types, steps=0):
        """Sets the state directly (tests). pos: (G, N, 2), types: (G, N)."""
        self.pos.copy_(torch.as_tensor(pos, dtype=torch.float32).reshape(self.G, self.N, 2))
        self.types.copy_(torch.as_tensor(types, dtype=torch.long).reshape(self.G, self.N))
        self.steps.fill_(steps)
        self.total_conversions.zero_()
        self.done.zero_()
        self.winner.fill_(-1)
        self._ema.copy_(self.pos)
        geo = self._geometry(self.pos, self.types)
        self._phi.copy_(self._potential(geo))
        self._obs.copy_(self._build_obs(self.pos, self.types, self.steps, geo))

    def observe(self):
        """(G, N, obs_dim) float32. The buffer is overwritten by the next step()/reset()."""
        return self._obs

    @property
    def populations(self):
        """(G, 3) number of agents of each type."""
        return self._counts(self.types)

    def step(self, actions):
        """actions: (G, N, 2) in [-1, 1].

        Returns (rewards (G, N), terminated (G,), truncated (G,), info). With auto_reset the
        observation and state already belong to the new games, while info describes the games that
        just ended ("length", "episode_conversions", "winner"). Without auto_reset a finished game
        has to be reset manually.
        """
        actions = torch.as_tensor(actions, dtype=torch.float32, device=self.device).reshape(self.G, self.N, 2)
        if not self._use_graph:
            return self._step_impl(actions, self.gen)
        if self._graph is None:
            self._capture()
        self._g_actions.copy_(actions)
        self._graph.replay()
        return self._g_out

    # ------------------------------------------------------------------ CUDA Graph

    def _capture(self):
        self._g_actions = torch.zeros(self.G, self.N, 2, device=self.device)
        snapshot = [t.clone() for t in self._state_tensors()]
        # warm-up on a side stream (required by CUDA Graphs), then restore the state
        stream = torch.cuda.Stream(self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._step_impl(self._g_actions, None)
        torch.cuda.current_stream(self.device).wait_stream(stream)
        self._graph = torch.cuda.CUDAGraph()
        # inside the graph, sample from the default CUDA generator (it is graph-safe)
        with torch.cuda.graph(self._graph):
            self._g_out = self._step_impl(self._g_actions, None)
        for buf, saved in zip(self._state_tensors(), snapshot):
            buf.copy_(saved)

    def _state_tensors(self):
        return [self.pos, self.types, self.steps, self.total_conversions, self.done,
                self.winner, self._ema, self._phi, self._obs]

    # ------------------------------------------------------------------ step

    def _step_impl(self, actions, gen):
        cfg, rc = self.cfg, self.rcfg

        a = actions.clamp(-1.0, 1.0)
        a = a / torch.linalg.vector_norm(a, dim=-1, keepdim=True).clamp(min=1.0)  # length <= 1
        pos = self.pos + a * cfg.speed
        if self._ally_min_dist > 0:
            pos = self._push_allies(pos, self.types)
        pos = torch.where(pos < self.lo, 2 * self.lo - pos, pos)  # bounce off the walls
        pos = torch.where(pos > self.hi, 2 * self.hi - pos, pos)
        pos = pos.clamp(self.lo, self.hi)

        dist, diff = self._distances(pos)
        types, converted, credit = self._resolve_collisions(dist, self.types)
        geo = self._relations(dist, diff, types)

        steps = self.steps + 1
        total_conv = self.total_conversions + converted.sum(dim=1)
        pops = self._counts(types)
        terminated = pops.max(dim=1).values == self.N
        winner = torch.where(terminated, pops.argmax(dim=1), -1)
        if cfg.episode_length > 0:
            truncated = ~terminated & (steps >= cfg.episode_length)
        else:
            truncated = torch.zeros_like(terminated)
        done = terminated | truncated

        # --- rewards (per agent) ---
        r = rc.convert_bonus * credit - rc.converted_penalty * converted.float()
        phi_new = self._potential(geo) * (~terminated)[:, None]
        r = r + rc.shaping_coef * (rc.gamma * phi_new - self._phi)

        edge = torch.minimum(pos - self.lo, self.hi - pos) < rc.wall_margin  # (G, N, 2)
        r = r - rc.wall_penalty * edge.any(dim=-1) - rc.corner_penalty * edge.all(dim=-1)

        ema = self._ema + rc.stagnation_alpha * (pos - self._ema)
        stuck = torch.linalg.vector_norm(pos - ema, dim=-1) < rc.stagnation_radius
        r = r - rc.stagnation_penalty * stuck
        r = r - rc.draw_penalty * truncated[:, None]

        info = {
            "populations": pops,                # (G, 3)
            "conversions": converted.sum(dim=1),  # (G,) in this step
            "winner": winner,                   # (G,) -1 = none
            "length": steps,                    # (G,) game length (valid when done)
            "episode_conversions": total_conv,  # (G,) conversions in the whole game (valid when done)
            "captures": credit,                 # (G, N) how many opponents the agent converted
            "converted": converted,             # (G, N) whether the agent was converted
        }

        # --- write the new state (in place) ---
        self.pos.copy_(pos)
        self.types.copy_(types)
        self.steps.copy_(steps)
        self.total_conversions.copy_(total_conv)
        self.done.copy_(done)
        self.winner.copy_(winner)
        self._ema.copy_(ema)
        if self.auto_reset:
            self._apply_reset(done, self._random_positions(gen))
            geo = self._geometry(self.pos, self.types)
            phi_new = self._potential(geo)
        self._phi.copy_(phi_new)
        self._obs.copy_(self._build_obs(self.pos, self.types, self.steps, geo))
        return r, terminated, truncated, info

    # ------------------------------------------------------------------ internals

    def _random_positions(self, gen):
        p = torch.rand(self.G, self.N, 2, generator=gen, device=self.device)
        return p * (self.hi - self.lo) + self.lo

    def _apply_reset(self, mask, new_pos):
        m2, m3 = mask[:, None], mask[:, None, None]
        self.pos.copy_(torch.where(m3, new_pos, self.pos))
        self.types.copy_(torch.where(m2, self._base_types, self.types))
        self.steps.copy_(torch.where(mask, 0, self.steps))
        self.total_conversions.copy_(torch.where(mask, 0, self.total_conversions))
        self.done.copy_(self.done & ~mask)
        self.winner.copy_(torch.where(mask, -1, self.winner))
        self._ema.copy_(torch.where(m3, self.pos, self._ema))

    def _push_allies(self, pos, types):
        """Allies closer than _ally_min_dist are pushed apart: each one moves by half of the excess
        overlap, away from the other (a few relaxation passes, as in simple soft-body physics).
        One pass moves an agent by at most half of the minimal distance."""
        same = (types[:, :, None] == types[:, None, :]) & ~self._eye  # (G, N, N)
        for _ in range(3):
            dist, diff = self._distances(pos)  # diff[g, i, j] = pos[j] - pos[i]
            depth = (self._ally_min_dist - dist).clamp(min=0) * same
            away = torch.where((dist > 1e-6)[..., None], -diff / dist.clamp(min=1e-6)[..., None], self._tie_dir)
            step = 0.5 * (depth[..., None] * away).sum(dim=2)
            # a big stack (a whole group converted in one place) spreads over a few steps, no jumps
            cap = 0.5 * self._ally_min_dist
            step = step * (cap / torch.linalg.vector_norm(step, dim=-1, keepdim=True).clamp(min=cap))
            pos = pos + step
        return pos

    def _counts(self, types):
        return (types[..., None] == self._arange3).sum(dim=1)

    def _distances(self, pos):
        diff = pos[:, None, :, :] - pos[:, :, None, :]  # diff[g, i, j] = pos[j] - pos[i]
        dist = torch.linalg.vector_norm(diff, dim=-1).masked_fill(self._eye, float("inf"))
        return dist, diff

    def _resolve_collisions(self, dist, types):
        """Collisions are resolved on 'clusters' of touching agents.

        In a cluster with exactly two types the losing type turns into the winning one.
        A cluster with all three types is a stalemate. Returns the new types, the mask of converted
        agents and the winners' 'credit' (how many losers fall to one winner).
        """
        G, N = self.G, self.N
        reach = ((dist <= 2 * self.cfg.agent_radius) | self._eye).float()
        # connected components: transitive closure by repeatedly squaring the adjacency matrix.
        # After k products all paths up to length 2^k are known, so ceil(log2 N) steps suffice.
        for _ in range(max(1, (N - 1).bit_length())):
            reach = (reach @ reach).clamp(max=1.0)
        labels = torch.where(reach > 0, self._arange, N).amin(dim=-1)  # smallest index in the cluster

        counts = torch.zeros(G, N * 3, device=self.device)
        counts.scatter_add_(1, labels * 3 + types, torch.ones(G, N, device=self.device))
        c = counts.view(G, N, 3).gather(1, labels[..., None].expand(G, N, 3))  # types in the agent's cluster

        pred = (types + 1) % 3
        prey = (types + 2) % 3
        c_pred = c.gather(-1, pred[..., None]).squeeze(-1)
        c_prey = c.gather(-1, prey[..., None]).squeeze(-1)
        c_own = c.gather(-1, types[..., None]).squeeze(-1)
        two_types = (c > 0).sum(dim=-1) == 2
        converted = two_types & (c_pred > 0)
        credit = torch.where(two_types & (c_prey > 0), c_prey / c_own, 0.0)
        return torch.where(converted, pred, types), converted, credit

    def _relations(self, dist, diff, types):
        rel = (types[:, None, :] - types[:, :, None]) % 3
        prey_d, prey_j = torch.where(rel == REL_PREY, dist, self._inf).min(dim=-1)
        pred_d, pred_j = torch.where(rel == REL_PREDATOR, dist, self._inf).min(dim=-1)
        return SimpleNamespace(dist=dist, diff=diff, rel=rel, prey_d=prey_d, prey_j=prey_j,
                               pred_d=pred_d, pred_j=pred_j)

    def _geometry(self, pos, types):
        return self._relations(*self._distances(pos), types)

    def _potential(self, geo):
        rc, cfg = self.rcfg, self.cfg
        b = cfg.board_size
        prey = torch.where(torch.isfinite(geo.prey_d), -rc.prey_weight * geo.prey_d / b, 0.0)
        pred = rc.predator_weight * geo.pred_d.clamp(max=rc.danger_radius) / b  # inf -> safe
        return prey + pred

    def _build_obs(self, pos, types, steps, geo):
        cfg, G, N = self.cfg, self.G, self.N
        b, R, K = cfg.board_size, cfg.vision_radius, cfg.vision_k
        kk = min(K, N - 1)

        # the K nearest neighbors (nearest first), visible only within the vision radius
        dk, idx = geo.dist.topk(kk, dim=-1, largest=False)
        vis = dk <= R
        rel_k = geo.rel.gather(2, idx)
        dxy = geo.diff.gather(2, idx[..., None].expand(G, N, kk, 2))
        neigh = torch.zeros(G, N, K, 5, device=self.device)
        neigh[:, :, :kk, 0:2] = dxy / R * vis[..., None]
        neigh[:, :, :kk, 2] = (vis & (rel_k == REL_ALLY)).float()
        neigh[:, :, :kk, 3] = (vis & (rel_k == REL_PREY)).float()
        neigh[:, :, :kk, 4] = (vis & (rel_k == REL_PREDATOR)).float()

        x, y = pos[..., 0], pos[..., 1]
        walls = torch.stack([x / b, y / b, (b - x) / b, (b - y) / b], dim=-1)

        pops = self._counts(types).float() / N
        shares = torch.stack([pops.gather(1, types), pops.gather(1, (types + 2) % 3),
                              pops.gather(1, (types + 1) % 3)], dim=-1)

        in_view = geo.dist <= R
        seen = torch.stack([(in_view & (geo.rel == rel)).sum(dim=-1)
                            for rel in (REL_ALLY, REL_PREY, REL_PREDATOR)], dim=-1).float() / N

        radar = []
        for d, j in ((geo.prey_d, geo.prey_j), (geo.pred_d, geo.pred_j)):
            exists = torch.isfinite(d)[..., None]
            vec = geo.diff.gather(2, j[..., None, None].expand(G, N, 1, 2)).squeeze(2) / b
            radar.append(torch.cat([vec * exists, exists.float()], dim=-1))

        t = steps.float() / cfg.episode_length if cfg.episode_length > 0 else steps.float() * 0
        time = t[:, None, None].expand(G, N, 1)

        obs = torch.cat([neigh.reshape(G, N, -1), walls, shares, seen, *radar, time], dim=-1)
        assert obs.shape[-1] == cfg.obs_dim
        return obs

    # ------------------------------------------------------------------ UI

    def snapshot(self, g: int = 0):
        pos = self.pos[g].cpu().tolist()
        types = self.types[g].cpu().tolist()
        winner = int(self.winner[g])
        return {
            "step": int(self.steps[g]),
            "agents": [[round(x, 3), round(y, 3), t] for (x, y), t in zip(pos, types)],
            "populations": {name: int(c) for name, c in zip(TYPE_NAMES, self.populations[g].tolist())},
            "done": bool(self.done[g]),
            "winner": TYPE_NAMES[winner] if winner >= 0 else None,
        }
