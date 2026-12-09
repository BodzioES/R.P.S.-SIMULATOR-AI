import pytest

pytest.importorskip("httpx2", reason="TestClient needs: pip install httpx2")
from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402
from app.sim import sessions  # noqa: E402
from conftest import SMALL  # noqa: E402


@pytest.fixture()
def client(tiny_run, monkeypatch):
    monkeypatch.setattr(sessions.registry, "dir", tiny_run)
    monkeypatch.setattr(sessions, "CMD_MIN_INTERVAL", 0.0)
    return TestClient(app)


def next_of(ws, kind, pred=lambda m: True, limit=200):
    for _ in range(limit):
        msg = ws.receive_json()
        if msg["type"] == kind and pred(msg):
            return msg
    raise AssertionError(f"no {kind} message")


def test_models_endpoint(client):
    data = client.get("/api/models").json()
    assert data["default_model"] == "tiny"
    assert data["models"][0]["env"] == SMALL.to_dict()


def test_trained_session_runs_with_checkpoint_conditions(client):
    with client.websocket_connect("/ws") as ws:
        hello = next_of(ws, "hello")
        assert hello["default_model"] == "tiny"
        ws.send_json({"cmd": "start", "mode": "trained"})
        st = next_of(ws, "state", lambda m: m["running"] and m["step"] > 2)
        assert st["policy"] == "AI (tiny)"
        assert st["board_size"] == SMALL.board_size
        assert st["speed"] == 1.0
        assert st["seconds"] == pytest.approx(st["step"] * sessions.TICK_SECONDS, abs=0.01)
        assert len(st["agents"]) == SMALL.num_agents
        ws.send_json({"cmd": "stop"})
        st = next_of(ws, "state", lambda m: not m["running"])


def test_sessions_are_independent(client):
    with client.websocket_connect("/ws") as a, client.websocket_connect("/ws") as b:
        next_of(a, "hello")
        next_of(b, "hello")
        a.send_json({"cmd": "start", "mode": "random"})
        next_of(a, "state", lambda m: m["running"] and m["step"] > 2)
        b.send_json({"cmd": "reset"})
        st_b = next_of(b, "state")
        assert st_b["running"] is False and st_b["step"] == 0


def test_invalid_commands_are_rejected(client):
    with client.websocket_connect("/ws") as ws:
        next_of(ws, "hello")
        for bad in ("not json", '{"cmd": "rm -rf"}', '{"cmd": "start", "mode": "god"}',
                    '{"cmd": "start", "mode": "trained", "model": "../../etc"}'):
            ws.send_text(bad)
            assert next_of(ws, "error")["message"]


def test_session_limit(client, monkeypatch):
    monkeypatch.setattr(sessions, "MAX_SESSIONS", 1)
    with client.websocket_connect("/ws") as a:
        next_of(a, "hello")
        with client.websocket_connect("/ws") as b:
            assert "full" in b.receive_json()["message"]


def test_speed_changes_tick_rate_and_game_time(client):
    with client.websocket_connect("/ws") as ws:
        next_of(ws, "hello")
        ws.send_json({"cmd": "speed", "value": 3})
        assert "speed" in next_of(ws, "error")["message"]
        ws.send_json({"cmd": "speed", "value": 0.5})
        assert next_of(ws, "state")["speed"] == 0.5
        ws.send_json({"cmd": "start", "mode": "random"})
        st = next_of(ws, "state", lambda m: m["running"] and m["step"] > 2)
        assert st["seconds"] == pytest.approx(st["step"] * sessions.TICK_SECONDS / 0.5, abs=0.01)
        ws.send_json({"cmd": "reset"})
        assert next_of(ws, "state", lambda m: m["step"] == 0)["seconds"] == 0
