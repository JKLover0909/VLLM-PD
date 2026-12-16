"""Tests cho session reset và idle timeout trên AbnormalService."""
from __future__ import annotations

import datetime as dt
import sqlite3
from unittest.mock import MagicMock

import pytest

from domain.abnormal.kb import KB
from domain.abnormal.service import AbnormalService


class FakeLLM:
    def chat(self, messages, tools=None):
        return {"content": "Đã kiểm tra sự cố.", "tool_calls": []}


@pytest.fixture()
def fake_client():
    client = MagicMock()
    client.username = "viewer"
    client.token = "tok_session_test"
    return client


def _insert_pending(db_path, action_id: str, thread_id: str) -> None:
    now = dt.datetime.now()
    later = (now + dt.timedelta(hours=1)).isoformat()
    with sqlite3.connect(str(db_path), check_same_thread=False, timeout=30) as conn:
        conn.execute(
            "INSERT INTO pending_actions (action_id, thread_id, kind, params, status, created_at, expires_at)"
            " VALUES (?, ?, 'create', '{}', 'pending', ?, ?)",
            (action_id, thread_id, now.isoformat(), later),
        )
        conn.commit()


def _action_status(db_path, action_id: str) -> str:
    with sqlite3.connect(str(db_path), check_same_thread=False, timeout=30) as conn:
        row = conn.execute(
            "SELECT status FROM pending_actions WHERE action_id = ?",
            (action_id,),
        ).fetchone()
        return row[0]


def _backdate_thread(db_path, thread_id: str, minutes: int) -> None:
    stale_ts = (dt.datetime.now() - dt.timedelta(minutes=minutes)).isoformat()
    with sqlite3.connect(str(db_path), check_same_thread=False, timeout=30) as conn:
        conn.execute(
            "UPDATE threads_index SET updated_at = ? WHERE thread_id = ?",
            (stale_ts, thread_id),
        )
        conn.commit()


def test_abnormal_reset_cancels_pending_actions_and_idle_timeout(tmp_path, fake_client):
    db_path = tmp_path / "abnormal.sqlite"
    svc = AbnormalService(db_path=db_path, kb=KB(), llm=FakeLLM())
    tid = "viewer:web:s1"
    other_tid = "viewer:web:s2"

    # 1. Explicit reset() cancels only target thread pending_actions
    svc.ask(fake_client, tid, "Kiểm tra sự cố")
    svc.ask(fake_client, other_tid, "Kiểm tra sự cố khác")
    _insert_pending(db_path, "act-1", tid)
    _insert_pending(db_path, "act-other", other_tid)

    svc.reset(tid)
    assert _action_status(db_path, "act-1") == "cancelled"
    assert _action_status(db_path, "act-other") == "pending"
    assert svc.get_thread(tid)["pending"] == []

    # 2. Idle timeout in ask() cancels pending_actions without deadlock
    _insert_pending(db_path, "act-2", tid)
    _backdate_thread(db_path, tid, minutes=35)
    out = svc.ask(fake_client, tid, "Kiểm tra lại")
    assert out["answer"] == "Đã kiểm tra sự cố."
    assert _action_status(db_path, "act-2") == "cancelled"

    # 3. Idle timeout in ask_stream() cancels pending_actions without deadlock
    _insert_pending(db_path, "act-3", tid)
    _backdate_thread(db_path, tid, minutes=35)
    events = list(svc.ask_stream(fake_client, tid, "Kiểm tra stream"))
    assert not [e for e in events if e.get("type") == "error"]
    assert any(e.get("type") == "done" for e in events)
    assert _action_status(db_path, "act-3") == "cancelled"


def test_confirm_and_cancel_require_pending_status_after_reset(tmp_path, fake_client):
    db_path = tmp_path / "abnormal.sqlite"
    svc = AbnormalService(db_path=db_path, kb=KB(), llm=FakeLLM())
    tid = "viewer:web:reset"

    svc.ask(fake_client, tid, "Kiểm tra sự cố")
    _insert_pending(db_path, "act-reset", tid)
    svc.reset(tid)
    assert _action_status(db_path, "act-reset") == "cancelled"

    assert svc.confirm(fake_client, tid, "act-reset") is None
    assert svc.cancel(fake_client, tid, "act-reset") is False
    assert _action_status(db_path, "act-reset") == "cancelled"
