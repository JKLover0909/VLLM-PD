import time

import pytest

from agent_core.llm import LLMBusy, gate_for
from domain.fivem1e import config
from domain.fivem1e.llm import LLMClient


class _Resp:
    status_code = 200
    text = ""

    def json(self):
        return {"choices": [{"message": {"content": "ok"}}]}


def test_chat_accepts_summary_kwargs(monkeypatch):
    llm = LLMClient(base_url="http://test-llm-summary:1/v1")
    bodies: list[dict] = []
    monkeypatch.setattr(llm.s, "post", lambda url, json=None, timeout=None: bodies.append(json) or _Resp())

    out = llm.chat([{"role": "user", "content": "x"}], max_tokens=700, gate_timeout_s=1.0)

    assert out["content"] == "ok"
    assert bodies[0]["max_tokens"] == 700


def test_gate_timeout_bounds_the_wait():
    url = "http://test-llm-busy:1/v1"
    gate = gate_for(url, config.LLM_SLOTS)
    held = [gate.acquire(timeout=0.1) for _ in range(config.LLM_SLOTS)]
    try:
        llm = LLMClient(base_url=url)
        t0 = time.perf_counter()
        with pytest.raises(LLMBusy):
            llm.chat([{"role": "user", "content": "x"}], gate_timeout_s=0.05)
        assert time.perf_counter() - t0 < 1.0
    finally:
        for ok in held:
            if ok:
                gate.release()
