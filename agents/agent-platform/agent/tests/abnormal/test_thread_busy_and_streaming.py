"""Tests cho ISSUE-024:
1. SSE stream hoàn tất mà không bị self-deadlock (phát answer và done, không có INTERNAL error).
2. ThreadBusy được map thành HTTP 409 với detail "Hội thoại <thread_id> đang xử lý câu trước."
   ở cả legacy chat và API v1.
3. ThreadBusy trong ask_stream worker phát sự kiện SSE error THREAD_BUSY.
"""
from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "agent"))
sys.path.insert(0, str(ROOT / "agent" / "apps" / "abnormal"))

import deps
from domain.abnormal.kb import KB
from domain.abnormal.service import AbnormalService, ThreadBusy
from server import app


def _raise(exc):
    return lambda *a, **k: (_ for _ in ()).throw(exc)


class FakeLLM:
    def chat(self, messages, tools=None):
        return {"content": "Phát hiện sự cố nhiệt độ cao.", "tool_calls": []}


@pytest.fixture()
def fake_client():
    client = MagicMock()
    client.username = "u"
    client.token = "tok_test"
    return client


@pytest.fixture()
def client(fake_client):
    app.dependency_overrides[deps.current_client] = lambda: ("k", fake_client)
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_ask_stream_emits_answer_and_done(tmp_path, fake_client):
    """Bug 1: ask_stream không bị deadlock với lock của chính nó, phát answer và done."""
    svc = AbnormalService(db_path=tmp_path / "t.sqlite", kb=KB(), llm=FakeLLM())
    events = list(svc.ask_stream(fake_client, "u:stream-1", "Kiểm tra sự cố"))

    errors = [e for e in events if e.get("type") == "error"]
    assert not errors, f"ask_stream không được có lỗi, nhận được: {errors}"

    answers = [e for e in events if e.get("type") == "answer"]
    assert len(answers) >= 1
    assert "nhiệt độ" in answers[-1]["text"]

    dones = [e for e in events if e.get("type") == "done"]
    assert len(dones) == 1


def test_legacy_chat_maps_thread_busy_to_409(client, monkeypatch):
    """Bug 2a: Legacy chat map ThreadBusy -> HTTP 409 detail 'Hội thoại <thread_id> đang xử lý câu trước.'"""
    tid = "viewer:web"
    monkeypatch.setattr(deps.SVC, "ask", _raise(ThreadBusy(tid)))
    res = client.post("/agent/chat", json={"message": "x"})
    assert res.status_code == 409
    assert res.json()["detail"] == f"Hội thoại {tid} đang xử lý câu trước."


def test_v1_chat_maps_thread_busy_to_409(client, monkeypatch):
    """Bug 2b: API v1 map ThreadBusy -> HTTP 409 detail 'THREAD_BUSY' (giống MSM)."""
    tid = client.post("/agent/v1/threads").json()["thread_id"]
    full_tid = f"u:{tid}"
    monkeypatch.setattr(deps.SVC, "ask", _raise(ThreadBusy(full_tid)))
    res = client.post(f"/agent/v1/threads/{tid}/messages", json={"message": "x"})
    assert res.status_code == 409
    assert res.json()["detail"] == "THREAD_BUSY"


def test_v1_stream_maps_thread_busy_before_streaming_to_409(client, monkeypatch):
    """Bug 2c: API v1 stream map ThreadBusy trước khi stream -> HTTP 409 detail 'THREAD_BUSY'."""
    tid = client.post("/agent/v1/threads").json()["thread_id"]
    full_tid = f"u:{tid}"
    monkeypatch.setattr(deps.SVC, "ask_stream", _raise(ThreadBusy(full_tid)))
    res = client.post(f"/agent/v1/threads/{tid}/messages/stream", json={"message": "x"})
    assert res.status_code == 409
    assert res.json()["detail"] == "THREAD_BUSY"


def test_ask_stream_emits_thread_busy_event(tmp_path, fake_client, monkeypatch):
    """Bug 2d: lỗi trong worker của ask_stream -> phát sự kiện SSE error code THREAD_BUSY.

    ask_stream chạy graph trực tiếp (không qua ask) nên cài lỗi vào đường lấy graph.
    """
    svc = AbnormalService(db_path=tmp_path / "t.sqlite", kb=KB(), llm=FakeLLM())
    monkeypatch.setattr(svc, "get_graph_for_client", _raise(ThreadBusy("u:1")))
    events = list(svc.ask_stream(fake_client, "u:1", "x"))
    errors = [e for e in events if e.get("type") == "error"]
    assert errors
    assert errors[-1]["code"] == "THREAD_BUSY"
    assert "đang xử lý câu trước" in errors[-1]["message"]
