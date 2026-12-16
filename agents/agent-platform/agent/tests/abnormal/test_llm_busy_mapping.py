"""Unit test cho ánh xạ LLMBusy: legacy /agent/chat -> 503, ask_stream -> SSE LLM_BUSY."""
from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "agent"))
sys.path.insert(0, str(ROOT / "agent" / "apps" / "abnormal"))

from agent_core.llm import LLMBusy

import deps
from server import app
from domain.abnormal.kb import KB
from domain.abnormal.service import AbnormalService


def _raise(exc):
    """Trả về callable ném ra `exc` khi được gọi với bất kỳ đối số nào."""
    return lambda *a, **k: (_ for _ in ()).throw(exc)


class _BusyLLM:
    def chat(self, messages, tools=None):
        raise LLMBusy("busy")


@pytest.fixture()
def fake_client():
    client = MagicMock()
    client.username = "u"
    return client


@pytest.fixture()
def client(fake_client):
    app.dependency_overrides[deps.current_client] = lambda: ("k", fake_client)
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_v1_maps_core_llmbusy_to_503(client, monkeypatch):
    tid = client.post("/agent/v1/threads").json()["thread_id"]
    monkeypatch.setattr(deps.SVC, "ask", _raise(LLMBusy("x")))
    res = client.post(f"/agent/v1/threads/{tid}/messages", json={"message": "x"})
    assert res.status_code == 503
    assert res.json()["detail"] == "LLM_BUSY"


def test_legacy_chat_maps_llmbusy_to_503(client, monkeypatch):
    monkeypatch.setattr(deps.SVC, "ask", _raise(LLMBusy("x")))
    res = client.post("/agent/chat", json={"message": "x"})
    assert res.status_code == 503
    assert res.json()["detail"] == "LLM_BUSY"


def test_ask_stream_emits_llm_busy(tmp_path, fake_client):
    """ask_stream chạy graph trực tiếp (không qua ask) nên tiêm LLM bận thay vì patch ask."""
    svc = AbnormalService(db_path=tmp_path / "t.sqlite", kb=KB(), llm=_BusyLLM())
    events = list(svc.ask_stream(fake_client, "u:1", "x"))
    errors = [e for e in events if e.get("type") == "error"]
    assert errors
    assert errors[-1]["code"] == "LLM_BUSY"


def test_legacy_chat_other_error_still_500(client, monkeypatch):
    monkeypatch.setattr(deps.SVC, "ask", _raise(ValueError("v")))
    res = client.post("/agent/chat", json={"message": "x"})
    assert res.status_code == 500
