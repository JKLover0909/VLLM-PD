"""`session_id` namespaces thread_id across Abnormal server endpoints."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[3]
for p in (str(ROOT), str(ROOT / "agent"), str(ROOT / "agent" / "apps" / "abnormal")):
    if p not in sys.path:
        sys.path.insert(0, p)

import deps  # noqa: E402
from domain.abnormal.service import ThreadBusy  # noqa: E402
from server import app  # noqa: E402

PDF = {"file": ("a.pdf", b"%PDF-1.4", "application/pdf")}
INVALID_IDS = ["../bad", "abc\n", "a:b"]


class FakeClient:
    def __init__(self):
        self.username = "u"
        self.uploads = []

    def upload(self, name, data, mime):
        self.uploads.append((name, data, mime))
        return f"https://files.test/{name}"


class FakeSVC:
    def __init__(self):
        self.calls = []
        self.asked = []
        self.feedback_calls = []

    def ask(self, client, thread_id, message, form_id=None, category=None, page=None,
            machine_id=None):
        self.asked.append((thread_id, message))
        return {"answer": "ok", "message_id": "mid-9", "tool_calls": [], "steps": [], "pills": []}

    def feedback(self, username, thread_id, message_id, score, comment=None):
        self.feedback_calls.append((username, thread_id, message_id, score, comment))

    def stop(self, thread_id):
        self.calls.append(("stop", thread_id))

    def add_upload(self, client, thread_id, name, url, data, mime):
        self.calls.append(("upload", thread_id))
        return {"ok": True}

    def confirm(self, client, thread_id, action_id):
        self.calls.append(("confirm", thread_id))
        return {"answer": "ok", "result": {"action_id": action_id}}

    def cancel(self, client, thread_id, action_id):
        self.calls.append(("cancel", thread_id))
        return True

    def reset(self, thread_id):
        self.calls.append(("reset", thread_id))


@pytest.fixture
def env(monkeypatch):
    svc = FakeSVC()
    web = FakeClient()
    monkeypatch.setattr(deps, "SVC", svc)
    app.dependency_overrides[deps.current_client] = lambda: ("k", web)
    yield SimpleNamespace(client=TestClient(app), svc=svc, web=web)
    app.dependency_overrides.clear()


@pytest.mark.parametrize("extra", [{}, {"session_id": None}, {"session_id": ""}])
def test_chat_falls_back_without_session_id(env, extra):
    res = env.client.post("/agent/chat", json={"message": "x", **extra})

    assert res.status_code == 200, res.text
    assert env.svc.asked == [("u:web", "x")]


def test_chat_scopes_thread_with_session_id(env):
    res = env.client.post("/agent/chat",
                          json={"message": "x", "session_id": "abc123"})

    assert res.status_code == 200, res.text
    assert env.svc.asked == [("u:web:abc123", "x")]


def test_feedback_scopes_thread_with_session_id(env):
    res = env.client.post("/agent/feedback",
                          json={"message_id": "mid-9", "score": 1, "session_id": "abc123"})

    assert res.status_code == 200, res.text
    assert env.svc.feedback_calls == [("u", "u:web:abc123", "mid-9", 1, None)]


def test_stop_scopes_thread_with_session_id(env):
    res = env.client.post("/agent/stop", json={"session_id": "abc123"})

    assert res.status_code == 200, res.text
    assert env.svc.calls == [("stop", "u:web:abc123")]


@pytest.mark.parametrize("kwargs", [{}, {"json": {}}, {"json": {"session_id": ""}}])
def test_stop_falls_back_without_session_id(env, kwargs):
    res = env.client.post("/agent/stop", **kwargs)

    assert res.status_code == 200, res.text
    assert env.svc.calls == [("stop", "u:web")]


def test_upload_scopes_thread_with_session_id(env):
    res = env.client.post("/agent/upload", files=PDF, data={"session_id": "abc123"})

    assert res.status_code == 200, res.text
    assert env.svc.calls == [("upload", "u:web:abc123")]


def test_confirm_scopes_thread_with_session_id(env):
    res = env.client.post("/agent/confirm",
                          json={"action_id": "a1", "session_id": "abc123"})

    assert res.status_code == 200, res.text
    assert env.svc.calls == [("confirm", "u:web:abc123")]


def test_cancel_scopes_thread_with_session_id(env):
    res = env.client.post("/agent/cancel",
                          json={"action_id": "a1", "session_id": "abc123"})

    assert res.status_code == 200, res.text
    assert env.svc.calls == [("cancel", "u:web:abc123")]


def test_reset_scopes_thread_with_session_id(env):
    res = env.client.post("/agent/reset", json={"session_id": "abc123"})

    assert res.status_code == 200, res.text
    assert env.svc.calls == [("reset", "u:web:abc123")]


@pytest.mark.parametrize("kwargs", [{}, {"json": {}}])
def test_reset_falls_back_without_body(env, kwargs):
    res = env.client.post("/agent/reset", **kwargs)

    assert res.status_code == 200, res.text
    assert env.svc.calls == [("reset", "u:web")]


def test_reset_returns_409_when_thread_busy(env, monkeypatch):
    def boom(thread_id):
        raise ThreadBusy(thread_id)

    monkeypatch.setattr(env.svc, "reset", boom)
    res = env.client.post("/agent/reset", json={"session_id": "abc123"})

    assert res.status_code == 409, res.text


def test_reset_returns_500_on_unexpected_error(env, monkeypatch):
    def boom(thread_id):
        raise RuntimeError("db")

    monkeypatch.setattr(env.svc, "reset", boom)
    res = env.client.post("/agent/reset", json={"session_id": "abc123"})

    assert res.status_code == 500, res.text


@pytest.mark.parametrize("sid", INVALID_IDS)
@pytest.mark.parametrize("path,payload", [
    ("/agent/chat", {"message": "x"}),
    ("/agent/feedback", {"message_id": "m", "score": 1}),
    ("/agent/stop", {}),
    ("/agent/confirm", {"action_id": "a1"}),
    ("/agent/cancel", {"action_id": "a1"}),
    ("/agent/reset", {}),
])
def test_invalid_session_id_is_422(env, path, payload, sid):
    res = env.client.post(path, json={**payload, "session_id": sid})

    assert res.status_code == 422, res.text
    assert env.svc.calls == [] and env.svc.asked == [] and env.svc.feedback_calls == []


@pytest.mark.parametrize("sid", INVALID_IDS)
def test_upload_invalid_session_id_is_422_and_does_not_upload(env, sid):
    res = env.client.post("/agent/upload", files=PDF, data={"session_id": sid})

    assert res.status_code == 422, res.text
    assert env.web.uploads == []
    assert env.svc.calls == []
