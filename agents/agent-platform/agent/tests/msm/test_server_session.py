"""`session_id` namespaces thread_id across MSM server endpoints."""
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
from domain.msm.service import ThreadBusy  # noqa: E402
from fakes import FakeClient  # noqa: E402

AUTH = {"Authorization": "Bearer tok-admin"}
PDF = {"file": ("a.pdf", b"%PDF-1.4", "application/pdf")}
INVALID_IDS = ["../bad", "abc\n", "a:b"]


class RecordingClient(FakeClient):
    def __init__(self, tables, username="admin"):
        super().__init__(tables, username)
        self.uploads = []

    def upload(self, name, data, mime):
        self.uploads.append((name, data, mime))
        return super().upload(name, data, mime)


class FakeSVC:
    def __init__(self):
        self.calls = []
        self.asked = []
        self.feedback_calls = []

    def ask(self, client, thread_id, text, page=None, machine_id=None):
        self.asked.append((thread_id, text))
        return {"answer": "ok", "pending": [], "tool_calls": [], "message_id": "mid-1"}

    def feedback(self, username, thread_id, message_id, score, comment=None):
        self.feedback_calls.append((username, thread_id, message_id, score, comment))

    def revise(self, client, thread_id, action_id, values):
        self.calls.append(("revise", thread_id))
        return {"pending": {"action_id": action_id}}

    def propose(self, client, thread_id, kind, values):
        self.calls.append(("propose", thread_id))
        return {"pending": {"kind": kind}}

    def lookup(self, client, thread_id, kind, q):
        self.calls.append(("lookup", thread_id))
        return []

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
    import server

    msm = RecordingClient(_tables(), username="admin")
    monkeypatch.setattr(deps, "client_for_token", lambda _auth: ("tok-admin", msm))
    svc = FakeSVC()
    monkeypatch.setattr(deps, "SVC", svc)
    return SimpleNamespace(client=TestClient(server.app), svc=svc, msm=msm)


@pytest.mark.parametrize("extra", [{}, {"session_id": None}, {"session_id": ""}])
def test_chat_falls_back_without_session_id(env, extra):
    res = env.client.post("/agent/chat", json={"message": "x", **extra}, headers=AUTH)

    assert res.status_code == 200, res.text
    assert env.svc.asked == [("admin:panel", "x")]


def test_chat_scopes_thread_with_session_id(env):
    res = env.client.post("/agent/chat",
                          json={"message": "x", "session_id": "abc123"}, headers=AUTH)

    assert res.status_code == 200, res.text
    assert env.svc.asked == [("admin:panel:abc123", "x")]


def test_feedback_scopes_thread_with_session_id(env):
    res = env.client.post("/agent/feedback",
                          json={"message_id": "mid-1", "score": 1, "session_id": "abc123"},
                          headers=AUTH)

    assert res.status_code == 200, res.text
    assert env.svc.feedback_calls == [("admin", "admin:panel:abc123", "mid-1", 1, None)]


def test_form_scopes_thread_with_session_id(env):
    res = env.client.post("/agent/form",
                          json={"kind": "x", "action_id": "a1", "values": {},
                                "session_id": "abc123"}, headers=AUTH)

    assert res.status_code == 200, res.text
    assert env.svc.calls == [("revise", "admin:panel:abc123")]


def test_lookup_scopes_thread_with_session_id(env):
    res = env.client.post("/agent/lookup",
                          json={"kind": "users", "session_id": "abc123"}, headers=AUTH)

    assert res.status_code == 200, res.text
    assert env.svc.calls == [("lookup", "admin:panel:abc123")]


def test_upload_scopes_thread_with_session_id(env):
    res = env.client.post("/agent/upload", files=PDF,
                          data={"session_id": "abc123"}, headers=AUTH)

    assert res.status_code == 200, res.text
    assert env.svc.calls == [("upload", "admin:panel:abc123")]


def test_confirm_scopes_thread_with_session_id(env):
    res = env.client.post("/agent/confirm",
                          json={"action_id": "a1", "session_id": "abc123"}, headers=AUTH)

    assert res.status_code == 200, res.text
    assert env.svc.calls == [("confirm", "admin:panel:abc123")]


def test_cancel_scopes_thread_with_session_id(env):
    res = env.client.post("/agent/cancel",
                          json={"action_id": "a1", "session_id": "abc123"}, headers=AUTH)

    assert res.status_code == 200, res.text
    assert env.svc.calls == [("cancel", "admin:panel:abc123")]


def test_reset_scopes_thread_with_session_id(env):
    res = env.client.post("/agent/reset", json={"session_id": "abc123"}, headers=AUTH)

    assert res.status_code == 200, res.text
    assert env.svc.calls == [("reset", "admin:panel:abc123")]


@pytest.mark.parametrize("kwargs", [{}, {"json": {}}])
def test_reset_falls_back_without_body(env, kwargs):
    res = env.client.post("/agent/reset", headers=AUTH, **kwargs)

    assert res.status_code == 200, res.text
    assert env.svc.calls == [("reset", "admin:panel")]


def test_reset_returns_409_when_thread_busy(env, monkeypatch):
    def boom(thread_id):
        raise ThreadBusy(thread_id)

    monkeypatch.setattr(env.svc, "reset", boom)
    res = env.client.post("/agent/reset", json={"session_id": "abc123"}, headers=AUTH)

    assert res.status_code == 409, res.text


def test_reset_returns_500_on_unexpected_error(env, monkeypatch):
    def boom(thread_id):
        raise RuntimeError("db")

    monkeypatch.setattr(env.svc, "reset", boom)
    res = env.client.post("/agent/reset", json={"session_id": "abc123"}, headers=AUTH)

    assert res.status_code == 500, res.text


@pytest.mark.parametrize("sid", INVALID_IDS)
@pytest.mark.parametrize("path,payload", [
    ("/agent/chat", {"message": "x"}),
    ("/agent/feedback", {"message_id": "m", "score": 1}),
    ("/agent/form", {"kind": "x", "action_id": "a1"}),
    ("/agent/lookup", {"kind": "users"}),
    ("/agent/confirm", {"action_id": "a1"}),
    ("/agent/cancel", {"action_id": "a1"}),
    ("/agent/reset", {}),
])
def test_invalid_session_id_is_422(env, path, payload, sid):
    res = env.client.post(path, json={**payload, "session_id": sid}, headers=AUTH)

    assert res.status_code == 422, res.text
    assert env.svc.calls == [] and env.svc.asked == [] and env.svc.feedback_calls == []


@pytest.mark.parametrize("sid", INVALID_IDS)
def test_upload_invalid_session_id_is_422_and_does_not_upload(env, sid):
    res = env.client.post("/agent/upload", files=PDF,
                          data={"session_id": sid}, headers=AUTH)

    assert res.status_code == 422, res.text
    assert env.msm.uploads == []
    assert env.svc.calls == []
