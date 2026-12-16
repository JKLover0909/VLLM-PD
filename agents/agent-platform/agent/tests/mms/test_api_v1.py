"""MMS upstream api_v1 (Meibook proxy): /agent/v1 health/threads/stream/stop, no auth."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

_HERE = Path(__file__).resolve().parent
_AGENT = _HERE.parents[1]
sys.path.insert(0, str(_AGENT))
sys.path.insert(0, str(_AGENT / "apps" / "mms"))

import os

os.environ.setdefault("AGENT_DATA_DIR", tempfile.mkdtemp(prefix="mms-test-data-"))
os.environ.setdefault("CHAINLIT_AUTH_SECRET", "mms-test-secret")

import deps  # noqa: E402
import server  # noqa: E402
from domain.mms.service import ThreadBusy  # noqa: E402

EVENTS = [
    {"type": "plan", "text": "Kế hoạch kiểm tra"},
    {"type": "tool_start", "tool": "get_downtime", "args": {"machine": "E201-01"}},
    {"type": "answer", "text": "Máy dừng do kẹt phôi", "tool_calls": [], "steps": [{"tool": "get_downtime"}]},
    {"type": "done", "result": {"answer": "Máy dừng do kẹt phôi"}},
]


class FakeService:
    def __init__(self, busy=False):
        self.busy = busy
        self.stream_calls = []
        self.stream_kwargs = []
        self.stop_calls = []

    def ask_stream(self, thread_id, message, ui_language=None):
        self.stream_calls.append((thread_id, message))
        self.stream_kwargs.append({"ui_language": ui_language})
        if self.busy:
            raise ThreadBusy(thread_id)
        return iter(list(EVENTS))

    def stop(self, thread_id):
        self.stop_calls.append(thread_id)


@pytest.fixture
def client(monkeypatch):
    fake = FakeService()
    monkeypatch.setattr(deps, "SVC", fake)
    return TestClient(server.app), fake


def test_health_ok_and_data_flag(client, monkeypatch):
    c, _ = client
    monkeypatch.delenv("MMS_VIEW_API_URL", raising=False)
    r = c.get("/agent/v1/health")
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is True
    assert body["service"] == "mms-agent"
    assert body["domain"] == "mms"
    assert body["engine"] == "graph"
    assert body["data_configured"] is False

    monkeypatch.setenv("MMS_VIEW_API_URL", "http://views.example.test")
    r = c.get("/agent/v1/health")
    assert r.status_code == 200
    assert r.json()["data_configured"] is True


def test_create_thread_returns_id(client):
    c, _ = client
    r = c.post("/agent/v1/threads", json={"title": "Hỏi máy E201"})
    assert r.status_code == 200
    tid = r.json()["thread_id"]
    assert isinstance(tid, str) and tid


def test_stream_sse_shape_and_terminal_done(client):
    c, fake = client
    r = c.post("/agent/v1/threads/t-1/messages/stream", json={"message": "Máy E201-01 hôm qua dừng vì lỗi gì?"})
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/event-stream")
    lines = [ln for ln in r.text.splitlines() if ln]
    assert lines and all(ln.startswith("data: ") for ln in lines)
    events = [json.loads(ln[len("data: "):]) for ln in lines]
    assert events[-1]["type"] == "done"
    assert fake.stream_calls == [("t-1", "Máy E201-01 hôm qua dừng vì lỗi gì?")]


def test_stream_busy_is_409(client, monkeypatch):
    c, _ = client
    monkeypatch.setattr(deps, "SVC", FakeService(busy=True))
    r = c.post("/agent/v1/threads/t-1/messages/stream", json={"message": "hỏi?"})
    assert r.status_code == 409
    assert r.json()["detail"] == "THREAD_BUSY"


def test_stop_calls_service_stop(client):
    c, fake = client
    r = c.post("/agent/v1/threads/t-42/stop")
    assert r.status_code == 200
    assert r.json() == {"ok": True}
    assert fake.stop_calls == ["t-42"]


def test_stream_forwards_ui_language(client):
    c, fake = client
    r = c.post(
        "/agent/v1/threads/t-1/messages/stream",
        json={"message": "Máy E201-01 hôm qua dừng vì lỗi gì?", "ui_language": "ja"},
    )
    assert r.status_code == 200
    assert fake.stream_kwargs[-1] == {"ui_language": "ja"}


def test_stream_forwards_language_alias_unchanged(client):
    c, fake = client
    r = c.post(
        "/agent/v1/threads/t-1/messages/stream",
        json={"message": "Máy E201-01 hôm qua dừng vì lỗi gì?", "language": "jp"},
    )
    assert r.status_code == 200
    # Forwarded verbatim; the service normalizes downstream.
    assert fake.stream_kwargs[-1] == {"ui_language": "jp"}


def test_empty_message_422(client):
    c, _ = client
    r = c.post("/agent/v1/threads/t-1/messages/stream", json={"message": ""})
    assert r.status_code == 422
