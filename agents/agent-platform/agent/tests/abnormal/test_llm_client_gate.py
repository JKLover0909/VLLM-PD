"""Abnormal LLMClient.chat must gate on the shared per-base-url semaphore (Task 4b)."""
from __future__ import annotations

import pytest
import requests

import agent_core.llm
from agent_core.llm import _reset_gates, gate_for
from domain.abnormal import config
from domain.abnormal.llm import LLMClient


@pytest.fixture(autouse=True)
def _gates(monkeypatch):
    _reset_gates()
    monkeypatch.setattr(config, "LLM_SLOTS", 1)
    monkeypatch.setattr(config, "LLM_QUEUE_TIMEOUT_S", 0.05)
    yield
    _reset_gates()


def test_gate_released_after_http_error(monkeypatch):
    client = LLMClient(base_url="http://t1/v1")
    held = []

    def fake(*a, **k):
        held.append(not gate_for("http://t1/v1", 1).acquire(blocking=False))
        raise requests.ConnectionError("down")

    monkeypatch.setattr(client.s, "post", fake)
    for _ in range(2):
        with pytest.raises(requests.ConnectionError):
            client.chat([{"role": "user", "content": "x"}])
    assert held == [True, True]
    assert gate_for("http://t1/v1", 1).acquire(blocking=False)


def test_busy_raises_core_llmbusy(monkeypatch):
    client = LLMClient(base_url="http://t2/v1")
    gate = gate_for("http://t2/v1", 1)
    calls = {"n": 0}

    def fake(*a, **k):
        calls["n"] += 1
        raise AssertionError("must not reach HTTP when gate is held")

    monkeypatch.setattr(client.s, "post", fake)
    assert gate.acquire()
    try:
        with pytest.raises(agent_core.llm.LLMBusy):
            client.chat([{"role": "user", "content": "x"}])
    finally:
        gate.release()
    assert calls["n"] == 0


def test_success_returns_message_and_releases(monkeypatch):
    client = LLMClient(base_url="http://t3/v1")

    class FakeResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return {"choices": [{"message": {"content": "ok"}}]}

    def fake(*a, **k):
        assert not gate_for("http://t3/v1", 1).acquire(blocking=False)
        return FakeResponse()

    monkeypatch.setattr(client.s, "post", fake)
    assert client.chat([{"role": "user", "content": "x"}]) == {"content": "ok"}
    assert gate_for("http://t3/v1", 1).acquire(blocking=False)
