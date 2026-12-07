import pytest
import torch

from app.config import EnvConfig, RewardConfig
from app.env.core import RPSBatch, beats

ROCK, PAPER, SCISSORS = 0, 1, 2
# nagrody bez kar pozycyjnych i shapingu -> latwo sprawdzic same przejecia
PLAIN = RewardConfig(shaping_coef=0.0, wall_penalty=0.0, corner_penalty=0.0,
                     stagnation_penalty=0.0, draw_penalty=0.0)
CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="brak GPU")


def make(per_type=1, board=10.0, reward=PLAIN, games=1, auto_reset=False, **kw):
    cfg = EnvConfig(board_size=board, agents_per_type=per_type, **kw)
    return RPSBatch(cfg, reward, n_games=games, seed=0, auto_reset=auto_reset)


def zeros(env):
    return torch.zeros(env.G, env.N, 2)


def test_rules():
    assert beats(ROCK, SCISSORS) and beats(SCISSORS, PAPER) and beats(PAPER, ROCK)
    assert not beats(SCISSORS, ROCK) and not beats(ROCK, ROCK)


def test_reset_shapes_and_bounds():
    env = make(per_type=5, games=4)
    assert env.populations.tolist() == [[5, 5, 5]] * 4
    assert env.pos.shape == (4, 15, 2)
    assert (env.pos >= env.lo).all() and (env.pos <= env.hi).all()


def test_collision_converts_and_rewards():
    env = make()
    env.set_state([[3, 3], [3.5, 3], [8, 8]], [ROCK, SCISSORS, PAPER])
    r, *_ = env.step(zeros(env))
    assert env.types[0].tolist() == [ROCK, ROCK, PAPER]
    assert r[0].tolist() == pytest.approx([1.0, -1.0, 0.0])


def test_three_types_in_one_cluster_is_stalemate():
    env = make()
    env.set_state([[3, 3], [3.5, 3], [3.25, 3.4]], [ROCK, PAPER, SCISSORS])
    env.step(zeros(env))
    assert env.types[0].tolist() == [ROCK, PAPER, SCISSORS]


def test_chain_cluster_is_one_component():
    # A-B dotykaja sie, B-C dotykaja sie, A-C nie -> jeden klaster
    env = make()
    env.set_state([[2, 5], [2.9, 5], [3.8, 5]], [PAPER, ROCK, ROCK])
    _, term, *_ = env.step(zeros(env))
    assert env.types[0].tolist() == [PAPER] * 3
    assert bool(term[0]) and int(env.winner[0]) == PAPER


def test_long_chain_needs_several_squarings():
    # lancuch 6 stykajacych sie agentow: paper na koncu przejmuje wszystkie kamienie
    env = make(per_type=2, board=20.0)
    pos = [[2 + 0.9 * i, 5] for i in range(5)] + [[18, 18]]
    env.set_state(pos, [PAPER, ROCK, ROCK, ROCK, ROCK, SCISSORS])
    env.step(zeros(env))
    assert env.types[0].tolist() == [PAPER] * 5 + [SCISSORS]


def test_move_reflects_off_wall_and_caps_speed():
    env = make(speed=1.0)
    env.set_state([[0.6, 5], [5, 5], [8, 8]], [ROCK, ROCK, PAPER])
    env.step(torch.tensor([[[-1.0, 0], [10, 0], [0, 0]]]))  # akcja 10 jest przycinana do dlugosci 1
    assert float(env.pos[0, 0, 0]) == pytest.approx(2 * env.lo - (0.6 - 1.0))
    assert float(env.pos[0, 1, 0]) == pytest.approx(6.0)


def test_episode_truncates_with_draw_penalty():
    env = make(episode_length=3, reward=RewardConfig(draw_penalty=1.0, shaping_coef=0, wall_penalty=0,
                                                     corner_penalty=0, stagnation_penalty=0))
    env.set_state([[1, 1], [5, 5], [9, 9]], [ROCK, PAPER, SCISSORS])
    for _ in range(2):
        _, term, trunc, _ = env.step(zeros(env))
        assert not (term | trunc).any()
    r, term, trunc, info = env.step(zeros(env))
    assert bool(trunc[0]) and not bool(term[0]) and int(info["winner"][0]) == -1
    assert torch.allclose(r, torch.full_like(r, -1.0))


def test_observation_shape_and_range():
    env = make(per_type=10, board=16.0, games=8, auto_reset=True)
    for _ in range(30):
        obs = env.observe()
        assert obs.shape == (8, 30, env.cfg.obs_dim) and obs.dtype == torch.float32
        assert torch.isfinite(obs).all() and obs.min() >= -1.0 and obs.max() <= 1.0
        env.step(torch.rand(8, 30, 2) * 2 - 1)


def test_observation_is_symmetric_across_factions():
    """Przemianowanie typow (R->P->S->R) nie zmienia obserwacji: siec widzi tylko relacje."""
    env = make(per_type=4, board=12.0)
    pos, types = env.pos.clone(), env.types.clone()
    obs_a = env.observe().clone()
    env.set_state(pos, (types + 1) % 3)
    assert torch.allclose(obs_a, env.observe())


def test_neighbor_relations():
    env = make(vision_k=2)
    env.set_state([[5, 5], [6, 5], [5, 3]], [ROCK, SCISSORS, PAPER])
    o = env.observe()[0, 0]
    # najblizszy: scissors (ofiara) 1.0 w prawo, potem paper (drapieznik) 2.0 w dol
    assert o[0:5].tolist() == pytest.approx([1 / 6, 0, 0, 1, 0])
    assert o[5:10].tolist() == pytest.approx([0, -2 / 6, 0, 0, 1])


def test_corner_and_stagnation_penalties():
    rc = RewardConfig(shaping_coef=0.0, draw_penalty=0.0)
    env = make(reward=rc)
    env.set_state([[0.6, 0.6], [5, 5], [9, 5]], [ROCK, PAPER, PAPER])
    r, *_ = env.step(zeros(env))
    assert float(r[0, 0]) == pytest.approx(-(rc.wall_penalty + rc.corner_penalty + rc.stagnation_penalty))
    assert float(r[0, 1]) == pytest.approx(-rc.stagnation_penalty)


def test_shaping_rewards_approaching_prey():
    rc = RewardConfig(wall_penalty=0, corner_penalty=0, stagnation_penalty=0, draw_penalty=0, gamma=1.0)
    env = make(reward=rc, speed=1.0)
    start = ([[2, 5], [8, 5], [5, 9]], [ROCK, SCISSORS, SCISSORS])
    env.set_state(*start)
    toward, *_ = env.step(torch.tensor([[[1.0, 0], [0, 0], [0, 0]]]))
    env.set_state(*start)
    away, *_ = env.step(torch.tensor([[[-1.0, 0], [0, 0], [0, 0]]]))
    assert float(toward[0, 0]) > 0 > float(away[0, 0])


def test_games_in_batch_are_independent_and_reset_by_mask():
    env = make(games=3)
    pos = [[[3, 3], [3.5, 3], [8, 8]], [[1, 1], [5, 5], [9, 9]], [[3, 3], [3.5, 3], [8, 8]]]
    env.set_state(pos, [[ROCK, SCISSORS, PAPER], [ROCK, PAPER, SCISSORS], [PAPER, ROCK, SCISSORS]])
    env.step(zeros(env))
    assert env.types.tolist() == [[ROCK, ROCK, PAPER], [ROCK, PAPER, SCISSORS], [PAPER, PAPER, SCISSORS]]
    before = env.pos.clone()
    env.reset(torch.tensor([False, True, False]))
    assert torch.equal(env.pos[0], before[0]) and torch.equal(env.pos[2], before[2])
    assert env.types[1].tolist() == [ROCK, PAPER, SCISSORS] and int(env.steps[1]) == 0


def test_auto_reset_restarts_finished_games():
    env = make(games=2, auto_reset=True)
    env.set_state([[[2, 5], [2.9, 5], [3.8, 5]], [[1, 1], [5, 5], [9, 9]]],
                  [[PAPER, ROCK, ROCK], [ROCK, PAPER, SCISSORS]])
    _, term, _, info = env.step(zeros(env))
    assert term.tolist() == [True, False]
    assert int(info["winner"][0]) == PAPER and int(info["length"][0]) == 1
    assert env.types[0].tolist() == [ROCK, PAPER, SCISSORS] and int(env.steps[0]) == 0  # nowa gra
    assert int(env.steps[1]) == 1


@CUDA
def test_cuda_graph_matches_eager_and_cpu():
    cfg = EnvConfig()
    envs = [RPSBatch(cfg, n_games=16, device=d, seed=1, cuda_graph=g, auto_reset=False)
            for d, g in (("cpu", False), ("cuda", False), ("cuda", True))]
    start_pos, start_types = envs[0].pos.clone(), envs[0].types.clone()
    for e in envs:
        e.set_state(start_pos.to(e.device), start_types.to(e.device))
    gen = torch.Generator().manual_seed(0)
    for _ in range(40):
        a = torch.rand(16, cfg.num_agents, 2, generator=gen) * 2 - 1
        outs = [e.step(a.to(e.device)) for e in envs]
        ref_r = outs[0][0]
        for e, (r, *_rest) in zip(envs[1:], outs[1:]):
            assert torch.allclose(r.cpu(), ref_r, atol=1e-4)
            assert torch.equal(e.types.cpu(), envs[0].types)
            assert torch.allclose(e.observe().cpu(), envs[0].observe(), atol=1e-4)
