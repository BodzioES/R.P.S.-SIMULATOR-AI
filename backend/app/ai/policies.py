"""Polityki sterujace agentami i ladowanie checkpointow.

Checkpoint to katalog checkpoints/<run>/ z plikami:
    config.json     - EnvConfig + RewardConfig + parametry treningu + wyniki ewaluacji
    best_model.pt   - najlepszy model wg combined_score (uzywany w demo)
    model.pt        - ostatni zapisany model
    train_state.pt  - model + optymalizator (do --resume)
Model jest ladowany TYLKO razem z jego config.json; kazda niezgodnosc konczy sie bledem,
zamiast po cichu dzialac w innych warunkach niz na treningu.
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
        raise CheckpointError(f"Brak {path}")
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
    """Poprawne checkpointy, najnowsze najpierw."""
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
            raise CheckpointError(f"{run_dir.name}: brak best_model.pt / model.pt")

        self.name = run_dir.name
        self.file = path.name
        self.env_cfg = EnvConfig.from_dict(cfg["env"])
        self.reward_cfg = RewardConfig.from_dict(cfg["reward"])
        self.results = cfg.get("results", {})
        try:
            self.model = ActorCritic.load(path, device)
        except (RuntimeError, KeyError) as e:
            raise CheckpointError(f"{self.name}: nie da sie wczytac {path.name}: {e}") from e
        if self.model.obs_dim != self.env_cfg.obs_dim:
            raise CheckpointError(f"{self.name}: model oczekuje {self.model.obs_dim} liczb obserwacji, "
                                  f"srodowisko daje {self.env_cfg.obs_dim}")
        self._lock = threading.Lock()  # jeden model wspoldzielony przez wiele sesji

    def act(self, obs):
        """Deterministycznie (srednia akcja) - tak samo jak w ewaluacji podczas treningu."""
        with self._lock:
            return self.model.act(obs, deterministic=True)
