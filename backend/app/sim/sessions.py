"""Simulation sessions: every WebSocket connection has its own independent game.

Client commands (JSON):  {"cmd": "start", "mode": "random"|"heuristic"|"trained", "model": "<name>"?}
                         {"cmd": "stop"}   {"cmd": "reset"}   {"cmd": "speed", "value": 0.25|0.5|1|2}
Server messages:         {"type": "hello", ...}  {"type": "state", ...}  {"type": "error", ...}
"""
import asyncio
import json
import logging
import os
import threading
import time
from pathlib import Path

import torch
from fastapi import WebSocket, WebSocketDisconnect

from ..ai.bots import HeuristicPolicy
from ..ai.policies import CheckpointError, RandomPolicy, TrainedPolicy, list_runs
from ..config import DEMO_TICK_SECONDS, EnvConfig
from ..env.core import RPSBatch

# A demo step is tiny (one game, 30 agents) and runs 30 times per second. With PyTorch's default of
# one thread per core, the idle threads spin between steps: one open demo took ~41 % of a 16-core
# CPU. One thread does a step in ~3 ms (of the 33 ms available) at ~1 % CPU. Training runs in its
# own process and is not affected.
torch.set_num_threads(1)

CHECKPOINTS_DIR = Path(os.getenv("RPS_CHECKPOINTS_DIR", Path(__file__).resolve().parents[2] / "checkpoints"))
MAX_SESSIONS = int(os.getenv("RPS_MAX_SESSIONS", "30"))
IDLE_STOP_SECONDS = int(os.getenv("RPS_IDLE_STOP_SECONDS", "900"))  # auto-pause after 15 min without commands
TICK_SECONDS = DEMO_TICK_SECONDS
WIN_PAUSE_SECONDS = 1.5
CMD_MIN_INTERVAL = 0.1
SPEEDS = (0.25, 0.5, 1.0, 2.0)  # playback speed: 1 = TICK_SECONDS per simulation step


class ModelRegistry:
    """List of checkpoints + cache of loaded models (one model for all sessions)."""

    def __init__(self, checkpoints_dir: Path):
        self.dir = checkpoints_dir
        self._cache: dict[str, TrainedPolicy] = {}
        self._lock = threading.Lock()

    def runs(self):
        return list_runs(self.dir)

    def run_info(self, name):
        return next((r for r in self.runs() if r["name"] == name), None)

    def default_name(self):
        runs = self.runs()
        return runs[0]["name"] if runs else None

    def get(self, name) -> TrainedPolicy:
        if self.run_info(name) is None:  # only names from the list -> no path traversal
            raise CheckpointError(f"Unknown model: {name}")
        with self._lock:
            if name not in self._cache:
                self._cache[name] = TrainedPolicy(self.dir / name)
            return self._cache[name]


log = logging.getLogger("rps.sessions")
registry = ModelRegistry(CHECKPOINTS_DIR)
_active_sessions = 0


class Session:
    def __init__(self, ws: WebSocket):
        self.ws = ws
        self.lock = asyncio.Lock()
        self._send_lock = asyncio.Lock()
        self.core = RPSBatch(EnvConfig())  # one game, CPU
        self.policy = None
        self.mode = None
        self.model_name = None
        self.running = False
        self.speed = 1.0
        self.elapsed = 0.0  # seconds of the current game at the speeds it was watched at
        self.last_cmd = 0.0
        self.last_activity = time.monotonic()

    # ---------------------------------------------------------------- sending

    async def send(self, payload: dict):
        async with self._send_lock:
            await self.ws.send_text(json.dumps(payload))

    async def send_error(self, message: str):
        await self.send({"type": "error", "message": message})

    def state(self):
        cfg = self.core.cfg
        label = {"random": "Random", "heuristic": "Bot (heuristic)",
                 "trained": f"AI ({self.model_name})"}.get(self.mode, "-")
        return {
            "type": "state",
            **self.core.snapshot(),
            "seconds": round(self.elapsed, 2),
            "speed": self.speed,
            "running": self.running,
            "mode": self.mode,
            "policy": label,
            "model": self.model_name,
            "board_size": cfg.board_size,
            "agent_radius": cfg.agent_radius,
            "episode_length": cfg.episode_length,
            "tick_seconds": TICK_SECONDS,
        }

    # ---------------------------------------------------------------- loops

    async def serve(self):
        runs = registry.runs()
        await self.send({
            "type": "hello",
            "models": [{"name": r["name"], "env": r["env"], "results": r["results"]} for r in runs],
            "default_model": runs[0]["name"] if runs else None,
        })
        await self.send(self.state())
        ticker = asyncio.create_task(self._tick_loop())
        try:
            while True:
                raw = await self.ws.receive_text()
                await self._handle(raw)
        except WebSocketDisconnect:
            pass
        finally:
            ticker.cancel()

    async def _tick_loop(self):
        while True:
            try:
                await self._tick()
            except asyncio.CancelledError:
                raise
            except Exception as e:  # e.g. a disconnect while sending or a model error
                log.exception("Simulation error in session")
                self.running = False
                try:
                    await self.send_error(f"Simulation error: {e}")
                except Exception:
                    return
            await asyncio.sleep(TICK_SECONDS / self.speed)

    async def _tick(self):
        if self.running and time.monotonic() - self.last_activity > IDLE_STOP_SECONDS:
            self.running = False
            await self.send(self.state())
        if not self.running:
            return
        async with self.lock:
            if self.running and not self._game_over():
                await asyncio.to_thread(self._advance)  # model + simulation outside the event loop
                self.elapsed += TICK_SECONDS / self.speed
                await self.send(self.state())
        if self._game_over():  # game over: a short pause to show the winner, then a new game
            await asyncio.sleep(WIN_PAUSE_SECONDS)
            async with self.lock:
                if self.running and self._game_over():
                    self._new_game()
                    await self.send(self.state())

    def _new_game(self, env_cfg=None):
        if env_cfg is None:
            self.core.reset()
        else:
            self.core = RPSBatch(env_cfg)
        self.elapsed = 0.0

    def _game_over(self):
        return bool(self.core.done[0])

    def _advance(self):
        actions = self.policy.act(self.core.observe()[0])
        self.core.step(actions[None])

    # ---------------------------------------------------------------- commands

    async def _handle(self, raw: str):
        now = time.monotonic()
        if now - self.last_cmd < CMD_MIN_INTERVAL:
            return await self.send_error("Too many commands at once.")
        self.last_cmd = self.last_activity = now
        try:
            msg = json.loads(raw)
            cmd = msg["cmd"]
        except (ValueError, KeyError, TypeError):
            return await self.send_error("Invalid command.")

        async with self.lock:
            if cmd == "start":
                await self._start(msg.get("mode"), msg.get("model"))
            elif cmd == "stop":
                self.running = False
            elif cmd == "reset":
                self._new_game()
            elif cmd == "speed":
                if msg.get("value") not in SPEEDS:
                    return await self.send_error(f"speed must be one of {list(SPEEDS)}.")
                self.speed = float(msg["value"])
            else:
                return await self.send_error(f"Unknown command: {cmd!r}")
            await self.send(self.state())

    async def _start(self, mode, model):
        if mode not in ("random", "heuristic", "trained"):
            return await self.send_error("mode must be 'random', 'heuristic' or 'trained'.")
        if model is not None and (not isinstance(model, str) or len(model) > 64):
            return await self.send_error("Invalid model name.")
        model = model or registry.default_name()

        if mode == "trained":
            if model is None:
                return await self.send_error("No trained model on the server.")
            try:
                policy = await asyncio.to_thread(registry.get, model)
            except CheckpointError as e:
                return await self.send_error(str(e))
            env_cfg = policy.env_cfg  # exactly the training conditions
        else:
            info = registry.run_info(model) if model else None
            # bots play on the same board as the model, so they can be compared
            env_cfg = EnvConfig.from_dict(info["env"]) if info else EnvConfig()
            policy = RandomPolicy() if mode == "random" else HeuristicPolicy(env_cfg)

        if (mode, model) != (self.mode, self.model_name) or env_cfg != self.core.cfg or self._game_over():
            self._new_game(env_cfg)  # new game when the mode / model changes
        self.policy, self.mode, self.model_name = policy, mode, model
        self.running = True


def active_sessions() -> int:
    return _active_sessions


async def handle_connection(ws: WebSocket):
    global _active_sessions
    await ws.accept()
    if _active_sessions >= MAX_SESSIONS:
        await ws.send_text(json.dumps({"type": "error", "message": "The server is full, try again in a moment."}))
        await ws.close(code=1013)
        return
    _active_sessions += 1
    try:
        await Session(ws).serve()
    finally:
        _active_sessions -= 1
