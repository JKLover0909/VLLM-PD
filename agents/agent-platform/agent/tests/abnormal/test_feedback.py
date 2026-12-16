"""`message_id` trong ChatOut + POST /agent/feedback (Abnormal server)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[3]
for p in (str(ROOT), str(ROOT / "agent"), str(ROOT / "agent" / "apps" / "abnormal")):
    if p not in sys.path:
        sys.path.insert(0, p)

import deps  # noqa: E402
from server import app  # noqa: E402


class FakeClient:
    username = "u"


class FakeSVC:
    def __init__(self):
        self.asked = []
        self.feedback_calls = []

    def ask(self, client, thread_id, message, form_id=None, category=None, page=None, machine_id=None):
        self.asked.append((thread_id, message))
        return {"answer": "ok", "message_id": "mid-9", "tool_calls": [], "steps": [], "pills": []}

    def feedback(self, username, thread_id, message_id, score, comment=None):
        self.feedback_calls.append((username, thread_id, message_id, score, comment))


@pytest.fixture
def env(monkeypatch):
    svc = FakeSVC()
    monkeypatch.setattr(deps, "SVC", svc)
    app.dependency_overrides[deps.current_client] = lambda: ("k", FakeClient())
    yield TestClient(app), svc
    app.dependency_overrides.clear()


def test_chat_returns_message_id(env):
    client, svc = env

    res = client.post("/agent/chat", json={"message": "Sự cố hôm nay"})

    assert res.status_code == 200, res.text
    assert res.json()["message_id"] == "mid-9"
    assert svc.asked == [("u:web", "Sự cố hôm nay")]


def test_feedback_records_with_web_thread(env):
    client, svc = env

    res = client.post("/agent/feedback",
                      json={"message_id": "mid-9", "score": -1, "comment": "sai"})

    assert res.status_code == 200, res.text
    assert res.json() == {"ok": True}
    assert svc.feedback_calls == [("u", "u:web", "mid-9", -1, "sai")]


def test_feedback_invalid_score_is_422(env):
    client, svc = env

    res = client.post("/agent/feedback", json={"message_id": "mid-9", "score": 0})

    assert res.status_code == 422
    assert svc.feedback_calls == []
