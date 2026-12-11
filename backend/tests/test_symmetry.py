import pytest
import torch

from app.ai.evolve import Population
from app.ai.model import ActorCritic
from app.ai.symmetry import TRANSFORMS, _vec, transform_obs
from app.config import RewardConfig
from app.env.core import RPSBatch
from conftest import SMALL


def _random_state(seed):
    g = torch.Generator().manual_seed(seed)
    N = SMALL.num_agents
    lo, hi = SMALL.agent_radius, SMALL.board_size - SMALL.agent_radius
    pos = lo + (hi - lo) * torch.rand(1, N, 2, generator=g)
    types = torch.arange(N).remainder(3)[None]
    return pos, types


@pytest.mark.parametrize("g", TRANSFORMS)
def test_transform_obs_matches_transformed_board(g):
    """Observation on the rotated/reflected board == transform_obs(observation on the original)."""
    pos, types = _random_state(0)
    env = RPSBatch(SMALL, RewardConfig(), n_games=1, seed=0)
    env.set_state(pos, types, steps=7)
    obs = env.observe().clone()

    c = SMALL.board_size / 2
    env.set_state(_vec(pos - c, *g) + c, types, steps=7)
    assert torch.allclose(env.observe(), transform_obs(obs, *g), atol=1e-5)


def test_symmetric_model_is_equivariant():
    torch.manual_seed(0)
    model = ActorCritic(SMALL.obs_dim, [32, 32], symmetric=True)
    pos, types = _random_state(1)
    env = RPSBatch(SMALL, RewardConfig(), n_games=1, seed=0)
    env.set_state(pos, types)
    obs = env.observe()[0]
    base = model.act(obs)
    assert base.norm(dim=-1).max() <= 1.0 + 1e-5
    for g in TRANSFORMS:
        assert torch.allclose(model.act(transform_obs(obs, *g)), _vec(base, *g), atol=1e-5)


def test_population_symmetric_act_matches_model(tmp_path):
    torch.manual_seed(0)
    base = ActorCritic(SMALL.obs_dim, [16, 16], symmetric=True)
    pop = Population(base, 3, symmetric=True)
    pop.copy_and_mutate(torch.tensor([1, 2]), torch.tensor([0, 0]), torch.tensor([0.1, 0.1]),
                        torch.Generator().manual_seed(0))
    obs = torch.randn(3 * 4, SMALL.obs_dim)
    out = pop.act(obs).view(3, 4, 2)
    for i in range(3):
        assert torch.allclose(out[i], pop.to_model(base, i).act(obs.view(3, 4, -1)[i]), atol=1e-5)

    base.save(tmp_path / "m.pt")  # the symmetric flag survives saving; old files (no flag) -> False
    assert ActorCritic.load(tmp_path / "m.pt").symmetric


def _persona_model():
    torch.manual_seed(0)
    model = ActorCritic(SMALL.obs_dim, [32, 32], symmetric=True, persona_dim=4, num_agents=SMALL.num_agents)
    with torch.no_grad():
        model.actor[0].weight[:, SMALL.obs_dim:].normal_()  # the persona really changes the moves
    return model


def test_persona_makes_agents_in_the_same_spot_move_differently():
    model = _persona_model()
    pos = torch.full((1, SMALL.num_agents, 2), 4.0)  # everyone stacked in one point
    pos[0, 1::3] += 1.5  # other factions slightly aside
    pos[0, 2::3] -= 1.5
    env = RPSBatch(SMALL, RewardConfig(), n_games=1, seed=0)
    env.set_state(pos, torch.arange(SMALL.num_agents).remainder(3)[None])
    acts = model.act(env.observe()[0])
    rocks = acts[0::3]  # identical observations, different personas
    assert (rocks[1:] - rocks[0]).norm(dim=-1).min() > 1e-3


@pytest.mark.parametrize("g", TRANSFORMS)
def test_persona_model_is_equivariant_with_flipped_handedness(g):
    """Rotated board -> rotated moves. Mirrored board -> mirrored moves once handedness flips sign."""
    model = _persona_model()
    pos, types = _random_state(2)
    env = RPSBatch(SMALL, RewardConfig(), n_games=1, seed=0)
    env.set_state(pos, types)
    obs = env.observe()[0].clone()
    base = model.act(obs)

    mirrored = (-1.0 if g[0] else 1.0) * g[1] * g[2] < 0
    with torch.no_grad():
        if mirrored:
            model.persona[:, 0].neg_()
    assert torch.allclose(model.act(transform_obs(obs, *g)), _vec(base, *g), atol=1e-5)


def test_population_with_persona_matches_model():
    model = _persona_model()
    pop = Population(model, 3, symmetric=True)
    pop.copy_and_mutate(torch.tensor([1, 2]), torch.tensor([0, 0]), torch.tensor([0.1, 0.1]),
                        torch.Generator().manual_seed(0))
    assert not torch.allclose(pop.persona[1], pop.persona[0])  # personas mutate too
    N = SMALL.num_agents
    obs = torch.randn(3 * 2 * N, SMALL.obs_dim)  # 3 members x 2 games x N agents
    out = pop.act(obs).view(3, 2 * N, 2)
    for i in range(3):
        assert torch.allclose(out[i], pop.to_model(model, i).act(obs.view(3, 2 * N, -1)[i]), atol=1e-5)
