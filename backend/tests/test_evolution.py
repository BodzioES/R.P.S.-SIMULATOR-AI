import json

import pytest
import torch

from app.ai.evolve import EvolutionConfig, Population, evolve
from app.ai.model import ActorCritic
from app.ai.policies import TrainedPolicy
from app.config import RewardConfig
from conftest import SMALL


def test_population_forward_matches_actor_and_mutation_changes_only_children():
    torch.manual_seed(0)
    base = ActorCritic(SMALL.obs_dim, [16, 16])
    pop = Population(base, 3)
    obs = torch.randn(3, 5, SMALL.obs_dim)
    assert torch.allclose(pop.forward(obs), base.actor(obs), atol=1e-5)

    gen = torch.Generator().manual_seed(0)
    pop.copy_and_mutate(torch.tensor([1, 2]), torch.tensor([0, 0]), torch.tensor([0.1, 0.1]), gen)
    out = pop.forward(obs)
    assert torch.allclose(out[0], base.actor(obs[0]), atol=1e-5)  # parent unchanged
    assert not torch.allclose(out[1], out[0]) and not torch.allclose(out[1], out[2])
    assert torch.allclose(pop.to_model(base, 1).actor(obs[1]), out[1], atol=1e-5)


def test_evolution_writes_loadable_checkpoint_and_resumes(tmp_path):
    ecfg = EvolutionConfig(population=4, generations=2, games_per_member=3, imitation_steps=0, eval_every=1,
                           eval_games_per_type=2, hidden=(16, 16), device="cpu")
    evolve("evo", SMALL, RewardConfig(), ecfg, checkpoints_dir=tmp_path, log_dir=tmp_path / "runs")
    run = tmp_path / "evo"
    for f in ("model.pt", "best_model.pt", "population.pt", "config.json"):
        assert (run / f).exists(), f
    cfg = json.loads((run / "config.json").read_text())
    assert cfg["training"]["method"] == "evolution" and cfg["results"]["generation"] == 2

    evolve("evo", SMALL, RewardConfig(), EvolutionConfig(generations=1, games_per_member=3, eval_every=1,
                                                         eval_games_per_type=2, device="cpu", population=4),
           checkpoints_dir=tmp_path, log_dir=tmp_path / "runs", resume=True)
    assert json.loads((run / "config.json").read_text())["results"]["generation"] == 3
    policy = TrainedPolicy(run)
    assert policy.model.persona_dim == EvolutionConfig().persona_dim  # persona on by default
    assert policy.act(torch.zeros(SMALL.num_agents, SMALL.obs_dim)).shape == (SMALL.num_agents, 2)


def test_init_from_model_without_persona_starts_identical(tmp_path):
    """--init-from an old model: the persona is added with zero weights, so the play is unchanged."""
    from app.ai.evaluate import evaluate_self_play

    ecfg = EvolutionConfig(population=2, generations=1, games_per_member=3, imitation_steps=0, eval_every=1,
                           eval_games_per_type=2, hidden=(16, 16), device="cpu", persona_dim=0)
    evolve("old", SMALL, RewardConfig(), ecfg, checkpoints_dir=tmp_path, log_dir=tmp_path / "runs")
    old = ActorCritic.load(tmp_path / "old" / "best_model.pt")
    new = old.with_persona(4, SMALL.num_agents)
    assert old.persona_dim == 0 and new.persona_dim == 4
    obs = torch.randn(5 * SMALL.num_agents, SMALL.obs_dim)
    assert torch.allclose(old.act(obs), new.act(obs), atol=1e-6)
    sp = evaluate_self_play(new.act, SMALL, RewardConfig(), 4)
    assert sp["stacking"] >= 0


def test_population_fitness_matches_combined_score():
    from app.ai.evaluate import combined_score
    from app.ai.evolve import population_fitness

    kd_r, kd_h = torch.tensor([10.8, 5.0, 1.0, 4.0, 11.4]), torch.tensor([0.83, 1.12, 1.2, 0.0, 4.16])
    dec = torch.tensor([1.0, 0.95, 1.0, 1.0, 0.2])
    corner = torch.tensor([0.1, 0.14, 0.3, 0.0, 0.35])
    expected = [combined_score(*x) for x in zip(kd_r.tolist(), kd_h.tolist(), dec.tolist(), corner.tolist())]
    assert torch.allclose(population_fitness(kd_r, kd_h, dec, corner), torch.tensor(expected))
    assert combined_score(11.4, 4.16, 0.2) < combined_score(5.0, 1.12, 1.0)  # rps-evo-1 loses to the imitated model
    assert combined_score(11.0, 3.88, 0.95, 0.51) == pytest.approx(3.88 * 0.2 / 0.51)  # rps-evo-2: corner penalty
