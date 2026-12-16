"""`message_id` trong /agent/chat + POST /agent/feedback (MSM server)."""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

APPS = Path(__file__).resolve().parents[2] / "apps" / "msm"
if str(APPS) not in sys.path:
    sys.path.insert(0, str(APPS))

import deps  # noqa: E402
from conftest import _tables  # noqa: E402
from fakes import FakeClient  # noqa: E402

AUTH = {"Authorization": "Bearer tok-admin"}


class FakeSVC:
    def __init__(self):
        self.asked = []
        self.feedback_calls = []
        self.feedback_error = None

    def ask(self, client, thread_id, text, page=None, machine_id=None):
        self.asked.append((thread_id, text))
        return {"answer": "ok", "pending": [], "tool_calls": [], "message_id": "mid-1"}

    def feedback(self, username, thread_id, message_id, score, comment=None):
        if self.feedback_error is not None:
            raise self.feedback_error
        self.feedback_calls.append((username, thread_id, message_id, score, comment))
        return 1


@pytest.fixture
def env(monkeypatch):
    import server

    client = FakeClient(_tables(), username="admin")
    monkeypatch.setattr(deps, "client_for_token", lambda _auth: ("tok-admin", client))
    svc = FakeSVC()
    monkeypatch.setattr(deps, "SVC", svc)
    return SimpleNamespace(client=TestClient(server.app), svc=svc)


def test_chat_returns_message_id(env):
    res = env.client.post("/agent/chat", json={"message": "Xem tổng quan"}, headers=AUTH)

    assert res.status_code == 200, res.text
    assert res.json()["message_id"] == "mid-1"
    assert env.svc.asked == [("admin:panel", "Xem tổng quan")]


def test_feedback_records_with_panel_thread(env):
    res = env.client.post("/agent/feedback",
                          json={"message_id": "mid-1", "score": 1, "comment": "hay"},
                          headers=AUTH)

    assert res.status_code == 200, res.text
    assert res.json() == {"ok": True}
    assert env.svc.feedback_calls == [("admin", "admin:panel", "mid-1", 1, "hay")]


def test_feedback_invalid_score_is_422(env):
    res = env.client.post("/agent/feedback",
                          json={"message_id": "mid-1", "score": 0},
                          headers=AUTH)

    assert res.status_code == 422
    assert env.svc.feedback_calls == []


def test_feedback_unknown_message_id_is_404(env):
    env.svc.feedback_error = KeyError("mid-x")

    res = env.client.post("/agent/feedback",
                          json={"message_id": "mid-x", "score": -1},
                          headers=AUTH)

    assert res.status_code == 404
