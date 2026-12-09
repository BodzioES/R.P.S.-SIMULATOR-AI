import json

import pytest
import torch

from app.ai.bots import HeuristicPolicy
from app.ai.evaluate import combined_score, evaluate_self_play, evaluate_vs_heuristic, evaluate_vs_random
from app.ai.policies import CheckpointError, RandomPolicy, TrainedPolicy, list_runs
from app.ai.train import train
from app.config import EnvConfig, RewardConfig
from conftest import SMALL, tiny_train_config


def test_random_policy_kd_is_about_one():
    res = evaluate_vs_random(RandomPolicy(0).act, SMALL, RewardConfig(), games_per_type=60)
    assert 0.7 < res["kd"] < 1.4
    sp = evaluate_self_play(RandomPolicy(0).act, SMALL, RewardConfig(), n_games=8)
    assert 0 <= sp["decisive_rate"] <= 1 and 0 < sp["mean_length"] <= SMALL.episode_length


def test_training_writes_complete_checkpoint(tiny_run):
    run = tiny_run / "tiny"
    for f in ("model.pt", "best_model.pt", "train_state.pt", "config.json"):
        assert (run / f).exists(), f
    cfg = json.loads((run / "config.json").read_text())
    assert cfg["env"] == SMALL.to_dict()
    assert cfg["obs_dim"] == SMALL.obs_dim
    assert "best_score" in cfg["results"] and "best_vs_heuristic" in cfg["results"] and "finished" in cfg["results"]
    assert [r["name"] for r in list_runs(tiny_run)] == ["tiny"]


def test_trained_policy_uses_checkpoint_conditions(tiny_run):
    policy = TrainedPolicy(tiny_run / "tiny")
    assert policy.env_cfg == SMALL and policy.file == "best_model.pt"
    act = policy.act(torch.zeros(9, SMALL.obs_dim))
    assert act.shape == (9, 2)


def test_mismatched_checkpoint_is_rejected(tiny_run):
    cfg_path = tiny_run / "tiny" / "config.json"
    original = cfg_path.read_text()
    try:
        cfg = json.loads(original)
        cfg["env"]["vision_k"] = 4
        cfg["obs_dim"] = EnvConfig(vision_k=4).obs_dim
        cfg_path.write_text(json.dumps(cfg))
        with pytest.raises(CheckpointError):
            TrainedPolicy(tiny_run / "tiny")
        cfg["obs_version"] = 1
        cfg_path.write_text(json.dumps(cfg))
        assert list_runs(tiny_run) == []
    finally:
        cfg_path.write_text(original)


def test_resume_keeps_checkpoint_conditions(tiny_run):
    other = EnvConfig(board_size=20.0)  # ignored on resume
    model = train("tiny", other, RewardConfig(), tiny_train_config(total_steps=64, eval_every_steps=10**9),
                  checkpoints_dir=tiny_run, log_dir=tiny_run / "runs", resume=True)
    assert model.obs_dim == SMALL.obs_dim
    cfg = json.loads((tiny_run / "tiny" / "config.json").read_text())
    assert cfg["env"] == SMALL.to_dict() and len(cfg["training_sessions"]) == 1
    assert cfg["results"]["game_steps"] == 320 + 64


def test_existing_run_is_not_overwritten(tiny_run):
    with pytest.raises(FileExistsError):
        train("tiny", SMALL, checkpoints_dir=tiny_run)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU")
def test_training_runs_on_gpu(tmp_path):
    model = train("gpu", SMALL, RewardConfig(), tiny_train_config(device="cuda"),
                  checkpoints_dir=tmp_path, log_dir=tmp_path / "runs")
    assert next(model.parameters()).is_cuda
    assert TrainedPolicy(tmp_path / "gpu").env_cfg == SMALL  # a GPU checkpoint loads on the CPU


def test_conversion_ends_agent_life():
    from app.ai.train import agent_life_ended

    game_done = torch.tensor([False, True])
    converted = torch.tensor([[True, False, False], [False, False, False]])
    assert agent_life_ended(game_done, converted).tolist() == [[True, False, False], [True, True, True]]


def test_gae_does_not_leak_rewards_across_a_conversion():
    from app.ai.train import compute_gae

    # agent 0: converted at step 0 (-1), then earns +5 in its new team
    rew = torch.tensor([[-1.0], [5.0]])
    val = torch.zeros(2, 1)
    done = torch.tensor([[1.0], [0.0]])
    adv = compute_gae(rew, val, done, torch.zeros(1), gamma=0.99, lam=0.95)
    assert adv[0, 0] == pytest.approx(-1.0)  # the gain from the new life does not "pay off" the penalty
    assert adv[1, 0] == pytest.approx(5.0)


def test_heuristic_bot_beats_random_and_ties_itself():
    bot = HeuristicPolicy(SMALL).act
    assert evaluate_vs_random(bot, SMALL, RewardConfig(), games_per_type=60)["kd"] > 1.5
    assert 0.7 < evaluate_vs_heuristic(bot, SMALL, RewardConfig(), games_per_type=60)["kd"] < 1.4


def test_combined_score_ranks_by_bot_kd():
    assert combined_score(4.0, 1.0) == pytest.approx(1.0)
    assert combined_score(4.0, 0.0) == 0.0
    assert combined_score(10.8, 0.83) < combined_score(5.0, 1.12)  # beating random players does not make up for play vs the bot
    assert combined_score(1.0, 1.2) == pytest.approx(0.6)  # below the floor vs random -> penalty


def test_imitation_learns_to_copy_the_bot():
    from app.ai.imitation import pretrain_from_bot
    from app.ai.model import ActorCritic

    torch.manual_seed(0)
    model = ActorCritic(SMALL.obs_dim, [64, 64])
    history = pretrain_from_bot(model, SMALL, RewardConfig(), "cpu", steps=600, n_games=64, log_every=10**9)
    assert history[-1][1] < 0.5 * history[0][1]  # the error vs the bot at least halves
    kd = evaluate_vs_random(lambda o: model.act(o, True), SMALL, RewardConfig(), games_per_type=40)["kd"]
    assert kd > 2.0  # the copied strategy clearly beats random players


def test_imitation_result_is_recorded(tiny_run):
    cfg = json.loads((tiny_run / "tiny" / "config.json").read_text())
    assert cfg["results"]["imitation"]["steps"] == 5


def test_kickstart_weight_decays_to_zero():
    from app.ai.train import kickstart_weight

    assert kickstart_weight(0, 100, 1.0, 0.5) == pytest.approx(1.0)
    assert kickstart_weight(25, 100, 1.0, 0.5) == pytest.approx(0.5)
    assert kickstart_weight(50, 100, 1.0, 0.5) == 0.0
    assert kickstart_weight(90, 100, 1.0, 0.5) == 0.0
    assert kickstart_weight(0, 100, 0.0, 0.5) == 0.0
