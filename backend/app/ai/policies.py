"""Policies that control agents, and checkpoint loading.

A checkpoint is a directory checkpoints/<run>/ with:
    config.json     - EnvConfig + RewardConfig + training parameters + evaluation results
    best_model.pt   - the best model by combined_score (played by the demo)
    model.pt        - the latest saved model
    train_state.pt  - model + optimizer (PPO --resume), population.pt - population (evolution --resume)
A model is loaded ONLY together with its config.json; any mismatch is an error instead of
silently running in different conditions than in training.
"""
import json
import threading
from pathlib import Path

import torch

from ..config import CHECKPOINT_FORMAT, OBS_VERSION, EnvConfig, RewardConfig
from .model import ActorCritic


class CheckpointError(Exception):
    pass


class RandomPolicy:
    def __init__(self, seed=None):
        self.seed = seed
        self._gens = {}

    def act(self, obs):
        dev = obs.device
        if dev not in self._gens:
            gen = torch.Generator(device=dev)
            gen.manual_seed(self.seed) if self.seed is not None else gen.seed()
            self._gens[dev] = gen
        return torch.rand(obs.shape[:-1] + (2,), generator=self._gens[dev], device=dev) * 2 - 1


def read_run_config(run_dir) -> dict:
    run_dir = Path(run_dir)
    path = run_dir / "config.json"
    if not path.exists():
        raise CheckpointError(f"Missing {path}")
    cfg = json.loads(path.read_text(encoding="utf-8"))
    if cfg.get("format") != CHECKPOINT_FORMAT:
        raise CheckpointError(f"{run_dir.name}: format {cfg.get('format')} != {CHECKPOINT_FORMAT}")
    if cfg.get("obs_version") != OBS_VERSION:
        raise CheckpointError(f"{run_dir.name}: obs_version {cfg.get('obs_version')} != {OBS_VERSION}")
    env_cfg = EnvConfig.from_dict(cfg["env"])
    if cfg.get("obs_dim") != env_cfg.obs_dim:
        raise CheckpointError(f"{run_dir.name}: obs_dim {cfg.get('obs_dim')} != {env_cfg.obs_dim}")
    return cfg


def model_file(run_dir) -> Path | None:
    run_dir = Path(run_dir)
    for name in ("best_model.pt", "model.pt"):
        if (run_dir / name).exists():
            return run_dir / name
    return None


def list_runs(checkpoints_dir) -> list[dict]:
    """Valid checkpoints, newest first."""
    checkpoints_dir = Path(checkpoints_dir)
    if not checkpoints_dir.exists():
        return []
    runs = []
    for d in checkpoints_dir.iterdir():
        if not d.is_dir() or model_file(d) is None:
            continue
        try:
            cfg = read_run_config(d)
        except (CheckpointError, ValueError, KeyError, json.JSONDecodeError):
            continue
        runs.append({
            "name": d.name,
            "file": model_file(d).name,
            "env": cfg["env"],
            "results": cfg.get("results", {}),
            "mtime": (d / "config.json").stat().st_mtime,
        })
    runs.sort(key=lambda r: r["mtime"], reverse=True)
    return runs


class TrainedPolicy:
    def __init__(self, run_dir, device="cpu"):
        run_dir = Path(run_dir)
        cfg = read_run_config(run_dir)
        path = model_file(run_dir)
        if path is None:
            raise CheckpointError(f"{run_dir.name}: no best_model.pt / model.pt")

        self.name = run_dir.name
        self.file = path.name
        self.env_cfg = EnvConfig.from_dict(cfg["env"])
        self.reward_cfg = RewardConfig.from_dict(cfg["reward"])
        self.results = cfg.get("results", {})
        try:
            self.model = ActorCritic.load(path, device)
        except (RuntimeError, KeyError) as e:
            raise CheckpointError(f"{self.name}: cannot load {path.name}: {e}") from e
        if self.model.obs_dim != self.env_cfg.obs_dim:
            raise CheckpointError(f"{self.name}: the model expects {self.model.obs_dim} observation values, "
                                  f"the environment provides {self.env_cfg.obs_dim}")
        self._lock = threading.Lock()  # one model shared by many sessions

    def act(self, obs):
        """Deterministic (mean action), exactly as in the evaluation during training."""
        with self._lock:
            return self.model.act(obs, deterministic=True)
