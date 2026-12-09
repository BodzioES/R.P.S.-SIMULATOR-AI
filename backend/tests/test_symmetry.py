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
