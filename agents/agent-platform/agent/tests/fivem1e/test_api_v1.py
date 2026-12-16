import hashlib
import json
import pytest
from fastapi.testclient import TestClient

from apps.fivem1e.server import app
from domain.fivem1e.client import Fivem1eAuthError, Fivem1eClient


@pytest.fixture
def fake_client(monkeypatch):
    class FakeClient:
        def __init__(self, username="view5m1e", password=None, token=None):
            self.username = username
            self.password = password
            self.token = token or "fake-jwt-token"

        def signin(self):
            if self.password != "valid_pass":
                raise Fivem1eAuthError("Đăng nhập 5M1E thất bại (HTTP 401)")
            return self.token

        def verify(self):
            if self.token == "invalid-token":
                raise Fivem1eAuthError("Token không hợp lệ")

        @classmethod
        def from_token(cls, token, username=""):
            c = cls(username=username or "view5m1e", token=token)
            return c

    monkeypatch.setattr("apps.fivem1e.deps.Fivem1eClient", FakeClient)
    monkeypatch.setattr("apps.fivem1e.server.Fivem1eClient", FakeClient)
    monkeypatch.setattr("domain.fivem1e.client.Fivem1eClient", FakeClient)
    return FakeClient


def test_health_v1():
    client = TestClient(app)
    r = client.get("/agent/v1/health")
    assert r.status_code == 200
    data = r.json()
    assert data["ok"] is True
    assert data["service"] == "fivem1e-agent"
    assert data["domain"] == "fivem1e"


def test_login_success(fake_client):
    client = TestClient(app)
    r = client.post("/agent/login", json={"username": "view5m1e", "password": "valid_pass"})
    assert r.status_code == 200
    data = r.json()
    assert data["token"] == "fake-jwt-token"
    assert data["user"]["username"] == "view5m1e"


def test_login_failed(fake_client):
    client = TestClient(app)
    r = client.post("/agent/login", json={"username": "view5m1e", "password": "wrong_pass"})
    assert r.status_code == 401


def test_threads_create_and_stream(monkeypatch, fake_client):
    def fake_ask_stream(client, thread_id, message, **kwargs):
        yield {"type": "plan", "steps": ["tra cứu báo cáo", "trả lời"]}
        yield {"type": "answer", "text": "Báo cáo tiến độ tốt.", "tool_calls": []}
        yield {"type": "done", "result": {"answer": "Báo cáo tiến độ tốt.", "tool_calls": []}}

    monkeypatch.setattr("apps.fivem1e.deps.SVC.ask_stream", fake_ask_stream)

    client = TestClient(app)
    headers = {"Authorization": "Bearer valid-token"}

    # Create thread
    r_thread = client.post("/agent/v1/threads", json={}, headers=headers)
    assert r_thread.status_code == 200
    tid = r_thread.json().get("thread_id")
    assert tid is not None

    # Stream message
    r_msg = client.post(f"/agent/v1/threads/{tid}/messages/stream", json={"message": "Chào bạn"}, headers=headers)
    assert r_msg.status_code == 200
    assert "text/event-stream" in r_msg.headers["content-type"]

    lines = [line.strip() for line in r_msg.text.split("\n") if line.startswith("data: ")]
    events = [json.loads(line[6:]) for line in lines]
    types = [e.get("type") for e in events]
    assert "plan" in types
    assert "answer" in types or "token" in types
    assert "done" in types


def test_threads_stop(monkeypatch, fake_client):
    called = []
    def fake_stop(thread_id):
        called.append(thread_id)

    monkeypatch.setattr("apps.fivem1e.deps.SVC.stop", fake_stop)

    client = TestClient(app)
    headers = {"Authorization": "Bearer valid-token"}
    r = client.post("/agent/v1/threads/th123/stop", headers=headers)
    assert r.status_code == 200
    assert r.json() == {"ok": True}
    assert len(called) == 1


HEADERS = {"Authorization": "Bearer valid-token"}


def _capture_stream(monkeypatch):
    seen = []

    def fake_ask_stream(client, thread_id, message, **kwargs):
        seen.append(thread_id)
        yield {"type": "done", "result": {"answer": "ok", "tool_calls": []}}

    monkeypatch.setattr("apps.fivem1e.deps.SVC.ask_stream", fake_ask_stream)
    return seen


def _capture_stop(monkeypatch):
    seen = []
    monkeypatch.setattr("apps.fivem1e.deps.SVC.stop", lambda thread_id: seen.append(thread_id))
    return seen


def test_stream_prefixes_client_username(monkeypatch, fake_client):
    seen = _capture_stream(monkeypatch)
    r = TestClient(app).post("/agent/v1/threads/abc123/messages/stream",
                             json={"message": "Chào"}, headers=HEADERS)
    assert r.status_code == 200
    assert seen == ["view5m1e:abc123"]


def test_stream_rejects_thread_id_with_colon(monkeypatch, fake_client):
    seen = _capture_stream(monkeypatch)
    r = TestClient(app).post("/agent/v1/threads/other:abc123/messages/stream",
                             json={"message": "Chào"}, headers=HEADERS)
    assert r.status_code == 400
    assert seen == []


def test_stop_prefixes_client_username(monkeypatch, fake_client):
    seen = _capture_stop(monkeypatch)
    r = TestClient(app).post("/agent/v1/threads/abc123/stop", headers=HEADERS)
    assert r.status_code == 200
    assert seen == ["view5m1e:abc123"]


def test_stream_accepts_own_prefixed_thread_id(monkeypatch, fake_client):
    seen = _capture_stream(monkeypatch)
    r = TestClient(app).post("/agent/v1/threads/view5m1e:abc123/messages/stream",
                             json={"message": "Chào"}, headers=HEADERS)
    assert r.status_code == 200
    assert seen == ["view5m1e:abc123"]


def test_stream_rejects_double_colon_even_with_own_prefix(monkeypatch, fake_client):
    seen = _capture_stream(monkeypatch)
    r = TestClient(app).post("/agent/v1/threads/view5m1e:other:abc/messages/stream",
                             json={"message": "Chào"}, headers=HEADERS)
    assert r.status_code == 400
    assert seen == []


def test_stop_rejects_thread_id_with_colon(monkeypatch, fake_client):
    seen = _capture_stop(monkeypatch)
    r = TestClient(app).post("/agent/v1/threads/other:abc123/stop", headers=HEADERS)
    assert r.status_code == 400
    assert seen == []


def test_stream_route_sets_views_delivered(monkeypatch, fake_client):
    seen = {}
    def fake_ask_stream(client, thread_id, message, **kwargs):
        seen.update(kwargs)
        yield {"type": "done", "result": {"answer": "ok", "tool_calls": []}}
    monkeypatch.setattr("apps.fivem1e.deps.SVC.ask_stream", fake_ask_stream)
    client = TestClient(app)
    headers = {"Authorization": "Bearer valid-token"}
    tid = client.post("/agent/v1/threads", json={}, headers=headers).json()["thread_id"]
    r = client.post(f"/agent/v1/threads/{tid}/messages/stream", json={"message": "Chào"}, headers=headers)
    assert r.status_code == 200 and seen == {"views_delivered": True}


def test_auth_error_event_evicts_cached_client(monkeypatch, fake_client):
    from apps.fivem1e import api_v1

    def fake_ask_stream(client, thread_id, message, **kwargs):
        yield {"type": "error", "code": "AUTH", "message": "Phiên đăng nhập 5M1E đã hết hạn"}

    monkeypatch.setattr("apps.fivem1e.deps.SVC.ask_stream", fake_ask_stream)
    r = TestClient(app).post("/agent/v1/threads/t1/messages/stream",
                             json={"message": "x"}, headers={"Authorization": "Bearer evict-token"})
    assert r.status_code == 200
    key = hashlib.sha256(b"evict-token").hexdigest()[:24]
    assert key not in api_v1.deps.CLIENTS


def _asgi_post_then_disconnect(path: str, body: dict, token: str, started):
    """Drive the real app (StreamingResponse, ASGI spec 2.3 as uvicorn) and disconnect once
    the LLM call has started. Returns (body chunks, seconds from disconnect to app return)."""
    import time

    import anyio

    chunks: list[bytes] = []
    marks: dict[str, float] = {}
    payload = json.dumps(body).encode()
    scope = {
        "type": "http", "asgi": {"version": "3.0", "spec_version": "2.3"}, "http_version": "1.1",
        "method": "POST", "scheme": "http", "path": path, "raw_path": path.encode(),
        "query_string": b"", "root_path": "", "client": ("test", 1), "server": ("test", 80),
        "headers": [(b"content-type", b"application/json"),
                    (b"authorization", f"Bearer {token}".encode())],
    }
    sent_body = False

    async def receive():
        nonlocal sent_body
        if not sent_body:
            sent_body = True
            return {"type": "http.request", "body": payload, "more_body": False}
        await anyio.to_thread.run_sync(started.wait, 5)
        marks["disconnect"] = time.perf_counter()
        return {"type": "http.disconnect"}

    async def send(message):
        if message["type"] == "http.response.body" and message.get("body"):
            chunks.append(message["body"])

    async def main():
        with anyio.fail_after(5):
            await app(scope, receive, send)
        marks["returned"] = time.perf_counter()

    anyio.run(main)
    return chunks, marks["returned"] - marks["disconnect"]


def test_client_disconnect_cancels_the_turn(monkeypatch, fake_client):
    import threading

    from langgraph.checkpoint.memory import MemorySaver

    from domain.fivem1e.service import Fivem1eService
    from fivem1e_fakes import BlockingLLM

    started, release = threading.Event(), threading.Event()
    llm = BlockingLLM([{"content": "Chào bạn.", "tool_calls": []}], started, release)
    svc = Fivem1eService(llm=llm, checkpointer=MemorySaver())
    monkeypatch.setattr("apps.fivem1e.deps.SVC", svc)

    chunks, window = _asgi_post_then_disconnect(
        "/agent/v1/threads/disc1/messages/stream", {"message": "Xin chào"}, "disc-token", started)

    full = "view5m1e:disc1"
    assert window < 1.0                      # app returned while the LLM call still blocked
    assert svc._cancels[full].is_set()       # Stop reached the running turn
    release.set()                            # the LLM call now returns "Chào bạn."
    lock = svc._lock(full)
    assert lock.acquire(timeout=3)           # worker ended
    lock.release()
    body = b"".join(chunks).decode()
    assert '"answer"' not in body and '"done"' not in body
    assert not svc._transcript.has_rows(full)
