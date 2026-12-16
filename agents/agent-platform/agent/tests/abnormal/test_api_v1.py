"""Unit test cho Agent API v1 (`/agent/v1`) — xác minh độ tương thích hợp đồng."""
from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "agent"))
sys.path.insert(0, str(ROOT / "agent" / "apps" / "abnormal"))

import deps
from server import app


class _FakeClient:
    username = "viewer"
    token = "tok_test"


def test_api_v1_health():
    client = TestClient(app)
    res = client.get("/agent/v1/health")
    assert res.status_code == 200
    data = res.json()
    assert data["ok"] is True
    assert "version" in data
    assert data["engine"] == "graph"


def test_api_v1_threads_lifecycle(monkeypatch):
    monkeypatch.setattr(deps, "client_for_token", lambda authorization: ("k", _FakeClient()))
    client = TestClient(app)

    # 1. Tạo thread mới
    create_res = client.post("/agent/v1/threads", json={"title": "Hội thoại kiểm thử"})
    assert create_res.status_code == 200
    thread_id = create_res.json().get("thread_id")
    assert thread_id is not None

    # 2. Lấy danh sách threads
    list_res = client.get("/agent/v1/threads")
    assert list_res.status_code == 200
    threads = list_res.json().get("threads")
    assert any(t["thread_id"] == thread_id for t in threads)

    # 3. Lấy chi tiết thread
    get_res = client.get(f"/agent/v1/threads/{thread_id}")
    assert get_res.status_code == 200
    thread_data = get_res.json()
    assert thread_data["thread_id"] == thread_id
    assert "messages" in thread_data
    assert "pending" in thread_data


def test_api_v1_messages(monkeypatch):
    monkeypatch.setattr(deps, "client_for_token", lambda authorization: ("k", _FakeClient()))
    client = TestClient(app)

    # Tạo thread
    create_res = client.post("/agent/v1/threads", json={"title": "Chat test"})
    thread_id = create_res.json()["thread_id"]

    # Mock ask để không phụ thuộc live MES/LLM
    monkeypatch.setattr(
        deps.SVC,
        "ask",
        lambda *args, **kwargs: {
            "answer": "Đây là câu trả lời giả lập",
            "tool_calls": [{"tool": "list_reports", "args": {}, "result": []}],
            "message_id": "msg_test_123",
            "pending": [],
            "clarify": [],
        },
    )

    msg_res = client.post(
        f"/agent/v1/threads/{thread_id}/messages",
        json={"message": "Kiểm tra sự cố"},
    )
    assert msg_res.status_code == 200
    data = msg_res.json()
    assert "answer" in data
    assert data["message_id"] == "msg_test_123"
    assert len(data["tool_steps"]) == 1
    assert "steps" in data
    assert "pills" in data

    # Kiểm tra stop
    stop_res = client.post(f"/agent/v1/threads/{thread_id}/stop")
    assert stop_res.status_code == 200
    assert stop_res.json() == {"ok": True}

    # Kiểm tra feedback
    fb_res = client.post(
        "/agent/v1/feedback",
        json={
            "thread_id": thread_id,
            "message_id": "msg_test_123",
            "score": 1,
            "comment": "Rất tốt",
        },
    )
    assert fb_res.status_code == 200
    assert fb_res.json() == {"ok": True}


def test_api_v1_digest(monkeypatch):
    monkeypatch.setattr(deps, "client_for_token", lambda authorization: ("k", _FakeClient()))
    client = TestClient(app)
    mock_digest = {"summary": "Báo cáo thử nghiệm", "total_abnormal": 5}
    monkeypatch.setattr("api_v1.build_digest", lambda *args, **kwargs: mock_digest)

    res = client.get("/agent/v1/digest?format=json")
    assert res.status_code == 200
    assert res.json() == mock_digest


class _UserClient:
    def __init__(self, username: str):
        self.username = username
        self.token = f"tok_{username}"


def _make_client(username: str, monkeypatch):
    monkeypatch.setattr(
        deps,
        "client_for_token",
        lambda authorization: ("k", _UserClient(username if authorization == f"Bearer tok_{username}" else "other")),
    )


def test_rename_thread_persisted_and_shown_by_get_threads(monkeypatch):
    monkeypatch.setattr(deps, "client_for_token", lambda authorization: ("k", _UserClient("alice")))
    client = TestClient(app)
    headers = {"Authorization": "Bearer tok_alice"}

    res = client.post("/agent/v1/threads", json={"title": "Tiêu đề cũ"}, headers=headers)
    assert res.status_code == 200
    tid = res.json()["thread_id"]

    patch_res = client.patch(f"/agent/v1/threads/{tid}", json={"title": "Tiêu đề mới"}, headers=headers)
    assert patch_res.status_code == 200
    assert patch_res.json() == {"ok": True}

    list_res = client.get("/agent/v1/threads", headers=headers)
    assert list_res.status_code == 200
    threads = list_res.json()["threads"]
    found = next((t for t in threads if t["thread_id"] == tid), None)
    assert found is not None
    assert found["title"] == "Tiêu đề mới"

    get_res = client.get(f"/agent/v1/threads/{tid}", headers=headers)
    assert get_res.status_code == 200
    assert get_res.json()["title"] == "Tiêu đề mới"


def test_rename_thread_404_other_user_and_unknown(monkeypatch):
    clients = {
        "Bearer tok_alice": _UserClient("alice"),
        "Bearer tok_bob": _UserClient("bob"),
    }
    monkeypatch.setattr(deps, "client_for_token", lambda auth: ("k", clients.get(auth, _UserClient("viewer"))))
    client = TestClient(app)

    res = client.post("/agent/v1/threads", json={"title": "Thread Alice"}, headers={"Authorization": "Bearer tok_alice"})
    tid = res.json()["thread_id"]

    # Bob cố sửa thread của Alice -> 404
    r_other = client.patch(f"/agent/v1/threads/{tid}", json={"title": "Hack title"}, headers={"Authorization": "Bearer tok_bob"})
    assert r_other.status_code == 404

    # Unknown thread -> 404
    r_unknown = client.patch("/agent/v1/threads/nonexistent-id", json={"title": "New title"}, headers={"Authorization": "Bearer tok_alice"})
    assert r_unknown.status_code == 404


def test_rename_thread_422_empty_and_over_60_chars(monkeypatch):
    monkeypatch.setattr(deps, "client_for_token", lambda authorization: ("k", _UserClient("alice")))
    client = TestClient(app)
    headers = {"Authorization": "Bearer tok_alice"}

    res = client.post("/agent/v1/threads", json={"title": "Valid"}, headers=headers)
    tid = res.json()["thread_id"]

    # Empty string -> 422
    assert client.patch(f"/agent/v1/threads/{tid}", json={"title": ""}, headers=headers).status_code == 422

    # Whitespace only -> 422
    assert client.patch(f"/agent/v1/threads/{tid}", json={"title": "   "}, headers=headers).status_code == 422

    # > 60 chars -> 422
    assert client.patch(f"/agent/v1/threads/{tid}", json={"title": "a" * 61}, headers=headers).status_code == 422

    # 60 chars -> 200
    r_ok = client.patch(f"/agent/v1/threads/{tid}", json={"title": "a" * 60}, headers=headers)
    assert r_ok.status_code == 200
    assert r_ok.json() == {"ok": True}


def test_delete_thread_success_and_removes_all_four_tables(monkeypatch):
    import sqlite3
    import datetime as dt

    monkeypatch.setattr(deps, "client_for_token", lambda authorization: ("k", _UserClient("alice")))
    client = TestClient(app)
    headers = {"Authorization": "Bearer tok_alice"}

    res = client.post("/agent/v1/threads", json={"title": "To Delete"}, headers=headers)
    tid = res.json()["thread_id"]
    full_tid = f"alice:{tid}"

    # Insert test data into messages, feedbacks, pending_actions
    now = dt.datetime.now().isoformat()
    later = (dt.datetime.now() + dt.timedelta(hours=1)).isoformat()
    with sqlite3.connect(str(deps.SVC.db_path), check_same_thread=False, timeout=30) as conn:
        conn.execute(
            "INSERT INTO messages (id, thread_id, role, content, tool_calls, created_at)"
            " VALUES ('msg-del-1', ?, 'user', 'hello', NULL, ?)",
            (full_tid, now),
        )
        conn.execute(
            "INSERT INTO feedbacks (id, thread_id, message_id, username, score, comment, created_at)"
            " VALUES ('fb-del-1', ?, 'msg-del-1', 'alice', 1, 'good', ?)",
            (full_tid, now),
        )
        conn.execute(
            "INSERT INTO pending_actions (action_id, thread_id, kind, params, status, created_at, expires_at)"
            " VALUES ('act-del-1', ?, 'test_act', '{}', 'pending', ?, ?)",
            (full_tid, now, later),
        )
        conn.commit()

    # Verify rows exist
    with sqlite3.connect(str(deps.SVC.db_path), check_same_thread=False, timeout=30) as conn:
        assert conn.execute("SELECT COUNT(*) FROM threads_index WHERE thread_id = ?", (full_tid,)).fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM messages WHERE thread_id = ?", (full_tid,)).fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM feedbacks WHERE thread_id = ?", (full_tid,)).fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM pending_actions WHERE thread_id = ?", (full_tid,)).fetchone()[0] == 1

    # DELETE
    del_res = client.delete(f"/agent/v1/threads/{tid}", headers=headers)
    assert del_res.status_code == 200
    assert del_res.json() == {"ok": True}

    # Verify all four tables cleared for this thread
    with sqlite3.connect(str(deps.SVC.db_path), check_same_thread=False, timeout=30) as conn:
        assert conn.execute("SELECT COUNT(*) FROM threads_index WHERE thread_id = ?", (full_tid,)).fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM messages WHERE thread_id = ?", (full_tid,)).fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM feedbacks WHERE thread_id = ?", (full_tid,)).fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM pending_actions WHERE thread_id = ?", (full_tid,)).fetchone()[0] == 0

    # GET /threads/{id} -> 404
    assert client.get(f"/agent/v1/threads/{tid}", headers=headers).status_code == 404

    # GET /threads does not contain it
    threads = client.get("/agent/v1/threads", headers=headers).json()["threads"]
    assert not any(t["thread_id"] == tid for t in threads)

    # Second delete -> 404
    del_again = client.delete(f"/agent/v1/threads/{tid}", headers=headers)
    assert del_again.status_code == 404


def test_delete_thread_409_when_locked(monkeypatch):
    monkeypatch.setattr(deps, "client_for_token", lambda authorization: ("k", _UserClient("alice")))
    client = TestClient(app)
    headers = {"Authorization": "Bearer tok_alice"}

    res = client.post("/agent/v1/threads", json={"title": "Locked"}, headers=headers)
    tid = res.json()["thread_id"]
    full_tid = f"alice:{tid}"

    lock = deps.SVC._lock(full_tid)
    assert lock.acquire(blocking=False)
    try:
        del_res = client.delete(f"/agent/v1/threads/{tid}", headers=headers)
        assert del_res.status_code == 409
        assert del_res.json()["detail"] == "THREAD_BUSY"
    finally:
        lock.release()


def test_delete_thread_404_unknown_and_other_user(monkeypatch):
    clients = {
        "Bearer tok_alice": _UserClient("alice"),
        "Bearer tok_bob": _UserClient("bob"),
    }
    monkeypatch.setattr(deps, "client_for_token", lambda auth: ("k", clients.get(auth, _UserClient("viewer"))))
    client = TestClient(app)

    res = client.post("/agent/v1/threads", json={"title": "Alice Thread"}, headers={"Authorization": "Bearer tok_alice"})
    tid = res.json()["thread_id"]

    # Bob attempts to delete Alice's thread -> 404
    assert client.delete(f"/agent/v1/threads/{tid}", headers={"Authorization": "Bearer tok_bob"}).status_code == 404

    # Unknown thread -> 404
    assert client.delete("/agent/v1/threads/nonexistent", headers={"Authorization": "Bearer tok_alice"}).status_code == 404


def test_rename_and_delete_does_not_touch_other_user_data(monkeypatch):
    import sqlite3

    clients = {
        "Bearer tok_alice": _UserClient("alice"),
        "Bearer tok_bob": _UserClient("bob"),
    }
    monkeypatch.setattr(deps, "client_for_token", lambda auth: ("k", clients.get(auth, _UserClient("viewer"))))
    client = TestClient(app)
    h_alice = {"Authorization": "Bearer tok_alice"}
    h_bob = {"Authorization": "Bearer tok_bob"}

    res_a = client.post("/agent/v1/threads", json={"title": "Alice Thread"}, headers=h_alice)
    tid_a = res_a.json()["thread_id"]
    res_b = client.post("/agent/v1/threads", json={"title": "Bob Thread"}, headers=h_bob)
    tid_b = res_b.json()["thread_id"]

    # Alice renames her thread
    client.patch(f"/agent/v1/threads/{tid_a}", json={"title": "Alice Thread Renamed"}, headers=h_alice)

    # Bob's thread unchanged
    threads_b = client.get("/agent/v1/threads", headers=h_bob).json()["threads"]
    assert threads_b[0]["title"] == "Bob Thread"

    # Alice deletes her thread
    del_a = client.delete(f"/agent/v1/threads/{tid_a}", headers=h_alice)
    assert del_a.status_code == 200

    # Bob's thread still exists intact
    threads_b_after = client.get("/agent/v1/threads", headers=h_bob).json()["threads"]
    assert len(threads_b_after) == 1
    assert threads_b_after[0]["title"] == "Bob Thread"
    assert client.get(f"/agent/v1/threads/{tid_b}", headers=h_bob).status_code == 200

