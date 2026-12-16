"""MMS app (S4 Task 1): FastAPI health/chat over deps.SVC, no auth.

Importing ``server`` must succeed without MMS_VIEW_API_URL configured and
without any LLM/views-API reachability (service construction is objects-only).
"""
from __future__ import annotations

import asyncio
import sys
import tempfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

_HERE = Path(__file__).resolve().parent
_AGENT = _HERE.parents[1]
sys.path.insert(0, str(_AGENT))  # agent/ -> domain.mms, apps._shared
sys.path.insert(0, str(_AGENT / "apps" / "mms"))  # -> server, deps, chat

import os

os.environ.setdefault("AGENT_DATA_DIR", tempfile.mkdtemp(prefix="mms-test-data-"))
os.environ.setdefault("CHAINLIT_AUTH_SECRET", "mms-test-secret")

import deps  # noqa: E402
import server  # noqa: E402
from domain.mms.service import ThreadBusy  # noqa: E402


class FakeService:
    def __init__(self, answer="fake answer", busy=False):
        self.answer = answer
        self.busy = busy
        self.calls = []

    def ask(self, thread_id, message):
        self.calls.append((thread_id, message))
        if self.busy:
            raise ThreadBusy(thread_id)
        return {"thread_id": thread_id, "answer": self.answer, "steps": [], "tool_calls": []}


@pytest.fixture
def client(monkeypatch):
    fake = FakeService()
    monkeypatch.setattr(deps, "SVC", fake)
    return TestClient(server.app), fake


def test_health_without_api_configured(client, monkeypatch):
    c, _ = client
    monkeypatch.delenv("MMS_VIEW_API_URL", raising=False)
    r = c.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["domain"] == "mms"
    assert body["data_configured"] is False


def test_health_with_api_configured(client, monkeypatch):
    c, _ = client
    monkeypatch.setenv("MMS_VIEW_API_URL", "http://views.example.test")
    r = c.get("/health")
    assert r.status_code == 200
    assert r.json()["data_configured"] is True
    assert r.json()["domain"] == "mms"


def test_chat_delegates_to_service(client):
    c, fake = client
    r = c.post("/agent/chat", json={"message": "Máy E201-01 hôm qua dừng vì lỗi gì?", "thread_id": "t-1"})
    assert r.status_code == 200
    assert r.json()["answer"] == "fake answer"
    assert fake.calls == [("t-1", "Máy E201-01 hôm qua dừng vì lỗi gì?")]


def test_chat_thread_busy_is_409(client, monkeypatch):
    c, _ = client
    monkeypatch.setattr(deps, "SVC", FakeService(busy=True))
    r = c.post("/agent/chat", json={"message": "hỏi?", "thread_id": "t-1"})
    assert r.status_code == 409
    assert r.json()["detail"] == "thread busy"


def test_chat_handler_returns_answer_and_busy_text():
    import chat

    ok = asyncio.run(chat.handle_message(FakeService(answer="trả lời"), "t-1", "câu hỏi"))
    assert ok == "trả lời"
    busy = asyncio.run(chat.handle_message(FakeService(busy=True), "t-1", "câu hỏi"))
    assert busy  # friendly Vietnamese text, not an exception
    assert "đang" in busy.lower() or "đợi" in busy.lower()
