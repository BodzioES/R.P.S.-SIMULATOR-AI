import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import EnvConfig, RewardConfig  # noqa: E402

SMALL = EnvConfig(board_size=8.0, agents_per_type=3, episode_length=20)


def tiny_train_config(**kw):
    from app.ai.train import TrainConfig

    base = dict(total_steps=320, n_games=4, n_steps=8, n_minibatches=2, n_epochs=1, hidden=[16],
                eval_every_steps=160, eval_games_per_type=2, log_every_iters=1, device="cpu",
                imitation_steps=5, critic_warmup_iters=1)
    return TrainConfig(**{**base, **kw})


@pytest.fixture(scope="session")
def tiny_run(tmp_path_factory):
    """Micro training on the CPU (seconds) -> a complete 'tiny' checkpoint for the tests."""
    from app.ai.train import train

    root = tmp_path_factory.mktemp("ckpt")
    train("tiny", SMALL, RewardConfig(), tiny_train_config(), checkpoints_dir=root, log_dir=root / "runs")
    return root
