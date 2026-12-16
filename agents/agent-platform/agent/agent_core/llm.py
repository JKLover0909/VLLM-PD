"""Generic client for an OpenAI-compatible LLM server."""
from __future__ import annotations

import json
import threading
import time
from typing import Callable

import requests

from . import config
from .audit.trace import log

GATE_SLICE_S = 1.0     # wait at most 1 s per gate attempt → emit `queued` early instead of hanging silently


class LLMBusy(RuntimeError):
    """The LLM queue was not served within LLM_QUEUE_TIMEOUT_S seconds."""


class LLMCancelled(RuntimeError):
    """The surrounding request was cancelled while waiting for an LLM slot."""


def parse_completion(text: str) -> dict:
    """Decode one completion body, ignoring anything a gateway appends after it.

    Some OpenAI-compatible gateways (the ClaudeRouter in front of the cloud models)
    return the JSON object plus extra trailing data; ``response.json()`` rejects that.
    """
    return json.JSONDecoder().raw_decode(text.lstrip())[0]


# The LLM server handles a fixed number of parallel requests; queue on the client
# side so callers fail fast instead of piling up behind the server.
LLM_GATE = threading.BoundedSemaphore(config.LLM_SLOTS)

_GATES: dict[str, threading.BoundedSemaphore] = {}
_GATE_SLOTS: dict[str, int] = {}
_GATES_LOCK = threading.Lock()


def gate_for(base_url: str, slots: int) -> threading.BoundedSemaphore:
    key = base_url.rstrip("/")
    with _GATES_LOCK:
        if key in _GATES:
            existing_slots = _GATE_SLOTS[key]
            if existing_slots != slots:
                log("llm.gate_slots_mismatch", base_url=key, kept=existing_slots, ignored=slots)
            return _GATES[key]
        gate = threading.BoundedSemaphore(slots)
        _GATES[key] = gate
        _GATE_SLOTS[key] = slots
        return gate


def _reset_gates() -> None:
    with _GATES_LOCK:
        _GATES.clear()
        _GATE_SLOTS.clear()



def _never_cancelled() -> bool:
    return False


def _noop_emit(_event: dict) -> None:
    return None


class LLM:
    def __init__(self, *, cancel_check: Callable[[], bool] | None = None,
                 emit: Callable[[dict], None] | None = None):
        self.s = requests.Session()
        if config.LLM_API_KEY:
            self.s.headers["Authorization"] = f"Bearer {config.LLM_API_KEY}"
        self._cancel_check = cancel_check or _never_cancelled
        self._emit = emit or _noop_emit

    def _wait_gate(self) -> None:
        """Wait for an LLM slot in 1 s slices; the first missed slice emits `queued` once."""
        deadline = time.monotonic() + config.LLM_QUEUE_TIMEOUT_S
        queued = False
        while True:
            if self._cancel_check():
                raise LLMCancelled()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            if LLM_GATE.acquire(timeout=min(GATE_SLICE_S, remaining)):
                return
            if time.monotonic() >= deadline:
                break
            if not queued:
                queued = True
                self._emit({"type": "queued", "label": "Đang xếp hàng chờ LLM…"})
        log("llm.busy", wait_s=config.LLM_QUEUE_TIMEOUT_S)
        raise LLMBusy(f"Hệ thống đang bận (chờ LLM quá {config.LLM_QUEUE_TIMEOUT_S:g} giây)")

    def chat(self, messages, tools=None, tool_choice: str | None = None) -> dict:
        if self._cancel_check():
            raise LLMCancelled()
        self._wait_gate()
        try:
            body = {"model": config.LLM_MODEL, "messages": messages, "temperature": 0.2, "max_tokens": 1500,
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
