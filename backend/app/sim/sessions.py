"""Sesje symulacji: kazde polaczenie WebSocket ma wlasna, niezalezna gre.

Komendy klienta (JSON):  {"cmd": "start", "mode": "random"|"heuristic"|"trained", "model": "<nazwa>"?}
                         {"cmd": "stop"}   {"cmd": "reset"}
Serwer wysyla:           {"type": "hello", ...}  {"type": "state", ...}  {"type": "error", ...}
"""
import asyncio
import json
import logging
import os
import threading
import time
from pathlib import Path

from fastapi import WebSocket, WebSocketDisconnect

from ..ai.bots import HeuristicPolicy
from ..ai.policies import CheckpointError, RandomPolicy, TrainedPolicy, list_runs
from ..config import EnvConfig
from ..env.core import RPSBatch

CHECKPOINTS_DIR = Path(os.getenv("RPS_CHECKPOINTS_DIR", Path(__file__).resolve().parents[2] / "checkpoints"))
MAX_SESSIONS = int(os.getenv("RPS_MAX_SESSIONS", "30"))
IDLE_STOP_SECONDS = int(os.getenv("RPS_IDLE_STOP_SECONDS", "900"))  # auto-pauza po 15 min bez komend
TICK_SECONDS = 1 / 30
WIN_PAUSE_SECONDS = 1.5
CMD_MIN_INTERVAL = 0.1


class ModelRegistry:
    """Lista checkpointow + cache zaladowanych modeli (jeden model na wszystkie sesje)."""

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
        if self.run_info(name) is None:  # tylko nazwy z listy -> brak path traversal
            raise CheckpointError(f"Nieznany model: {name}")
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
        self.core = RPSBatch(EnvConfig())  # jedna gra, CPU
        self.policy = None
        self.mode = None
        self.model_name = None
        self.running = False
        self.last_cmd = 0.0
        self.last_activity = time.monotonic()

    # ---------------------------------------------------------------- wysylanie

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
            "running": self.running,
            "mode": self.mode,
            "policy": label,
            "model": self.model_name,
            "board_size": cfg.board_size,
            "agent_radius": cfg.agent_radius,
            "episode_length": cfg.episode_length,
        }

    # ---------------------------------------------------------------- petle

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
            except Exception as e:  # np. rozlaczenie w trakcie wysylania albo blad modelu
                log.exception("Blad symulacji w sesji")
                self.running = False
                try:
                    await self.send_error(f"Blad symulacji: {e}")
                except Exception:
                    return
            await asyncio.sleep(TICK_SECONDS)

    async def _tick(self):
        if self.running and time.monotonic() - self.last_activity > IDLE_STOP_SECONDS:
            self.running = False
            await self.send(self.state())
        if not self.running:
            return
        async with self.lock:
            if self.running and not self._game_over():
                await asyncio.to_thread(self._advance)  # model + symulacja poza petla zdarzen
                await self.send(self.state())
        if self._game_over():  # koniec gry: chwila pauzy na pokazanie zwyciezcy i nowa gra
            await asyncio.sleep(WIN_PAUSE_SECONDS)
            async with self.lock:
                if self.running and self._game_over():
                    self.core.reset()
                    await self.send(self.state())

    def _game_over(self):
        return bool(self.core.done[0])

    def _advance(self):
        actions = self.policy.act(self.core.observe()[0])
        self.core.step(actions[None])

    # ---------------------------------------------------------------- komendy

    async def _handle(self, raw: str):
        now = time.monotonic()
        if now - self.last_cmd < CMD_MIN_INTERVAL:
            return await self.send_error("Za duzo komend naraz.")
        self.last_cmd = self.last_activity = now
        try:
            msg = json.loads(raw)
            cmd = msg["cmd"]
        except (ValueError, KeyError, TypeError):
            return await self.send_error("Niepoprawna komenda.")

        async with self.lock:
            if cmd == "start":
                await self._start(msg.get("mode"), msg.get("model"))
            elif cmd == "stop":
                self.running = False
            elif cmd == "reset":
                self.core.reset()
            else:
                return await self.send_error(f"Nieznana komenda: {cmd!r}")
            await self.send(self.state())

    async def _start(self, mode, model):
        if mode not in ("random", "heuristic", "trained"):
            return await self.send_error("mode musi byc 'random', 'heuristic' albo 'trained'.")
        if model is not None and (not isinstance(model, str) or len(model) > 64):
            return await self.send_error("Niepoprawna nazwa modelu.")
        model = model or registry.default_name()

        if mode == "trained":
            if model is None:
                return await self.send_error("Brak wytrenowanego modelu na serwerze.")
            try:
                policy = await asyncio.to_thread(registry.get, model)
            except CheckpointError as e:
                return await self.send_error(str(e))
            env_cfg = policy.env_cfg  # dokladnie warunki z treningu
        else:
            info = registry.run_info(model) if model else None
            # boty graja na tej samej planszy co model, zeby dalo sie je porownac
            env_cfg = EnvConfig.from_dict(info["env"]) if info else EnvConfig()
            policy = RandomPolicy() if mode == "random" else HeuristicPolicy(env_cfg)

        if (mode, model) != (self.mode, self.model_name) or env_cfg != self.core.cfg or self._game_over():
            self.core = RPSBatch(env_cfg)  # nowa gra przy zmianie trybu / modelu
        self.policy, self.mode, self.model_name = policy, mode, model
        self.running = True


def active_sessions() -> int:
    return _active_sessions


async def handle_connection(ws: WebSocket):
    global _active_sessions
    await ws.accept()
    if _active_sessions >= MAX_SESSIONS:
        await ws.send_text(json.dumps({"type": "error", "message": "Serwer jest pelny, sprobuj za chwile."}))
        await ws.close(code=1013)
        return
    _active_sessions += 1
    try:
        await Session(ws).serve()
    finally:
        _active_sessions -= 1
