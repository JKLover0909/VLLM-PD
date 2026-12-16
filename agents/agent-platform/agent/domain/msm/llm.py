"""Client gọi llama-server (OpenAI-compatible)."""
from __future__ import annotations

import time

import requests

from agent_core.llm import gate_for, parse_completion

from . import config, streaming
from .trace import log

GATE_SLICE_S = 1.0     # mỗi lần chờ gate tối đa 1 s → phát `queued` sớm thay vì treo im lặng


class LLMBusy(RuntimeError):
    """Hàng đợi LLM quá LLM_QUEUE_TIMEOUT_S giây."""


# llama-server chạy -np 4: chỉ 4 request được xử lý cùng lúc; xếp hàng ở client để trả 503 sớm.
LLM_GATE = gate_for(config.LLM_BASE_URL, config.LLM_SLOTS)


class LLM:
    def __init__(self):
        self.s = requests.Session()
        if config.LLM_API_KEY:
            self.s.headers["Authorization"] = f"Bearer {config.LLM_API_KEY}"

    def _wait_gate(self, timeout_s: float | None = None) -> None:
        """Chờ slot LLM theo từng nhịp 1 s; hụt nhịp đầu → phát `queued` đúng một lần."""
        timeout = config.LLM_QUEUE_TIMEOUT_S if timeout_s is None else timeout_s
        deadline = time.monotonic() + timeout
        queued = False
        while True:
            if streaming.cancelled():
                raise streaming.Cancelled()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            if LLM_GATE.acquire(timeout=min(GATE_SLICE_S, remaining)):
                return
            if time.monotonic() >= deadline:
                break
            if not queued:
                queued = True
                streaming.emit({"type": "queued", "label": "Đang xếp hàng chờ LLM…"})
        log("llm.busy", wait_s=timeout)
        raise LLMBusy(f"Hệ thống đang bận (chờ LLM quá {timeout:g} giây)")

    def chat(self, messages, tools=None, tool_choice: str | None = None,
             max_tokens: int | None = None, gate_timeout_s: float | None = None) -> dict:
        if streaming.cancelled():
            raise streaming.Cancelled()
        self._wait_gate(gate_timeout_s)
        try:
            mt = 1500 if max_tokens is None else max_tokens
            body = {"model": config.LLM_MODEL, "messages": messages, "temperature": 0.2, "max_tokens": mt,
                    "stream": False,
                    "chat_template_kwargs": {"enable_thinking": config.LLM_THINKING}}
            if tools:
                body["tools"] = tools
                if tool_choice:
                    body["tool_choice"] = tool_choice
            t0 = time.perf_counter()
            r = self.s.post(f"{config.LLM_BASE_URL}/chat/completions", json=body, timeout=config.LLM_TIMEOUT_S)
            r.raise_for_status()
            try:
                d = r.json()
            except ValueError:                      # gateway appended extra data
                d = parse_completion(r.text)
            log("llm", ms=round((time.perf_counter() - t0) * 1000), usage=d.get("usage"))
            return d["choices"][0]["message"]
        finally:
            LLM_GATE.release()
