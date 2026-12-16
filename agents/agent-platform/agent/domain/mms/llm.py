"""OpenAI-compatible LLM client for the MMS Agent."""
from __future__ import annotations

import time
from typing import Any

import requests

from agent_core.config import (
    LLM_API_KEY,
    LLM_MODEL,
    LLM_QUEUE_TIMEOUT_S,
    LLM_THINKING,
    LLM_TIMEOUT_S,
    llm_settings,
)
from agent_core.llm import LLMBusy, gate_for


class LLMClient:
    def __init__(self, base_url: str | None = None, model: str | None = None, api_key: str | None = None):
        settings = llm_settings("mms")
        self.base_url = (base_url or settings.base_url).rstrip("/")
        self.model = model or LLM_MODEL
        self.slots = settings.slots
        self.s = requests.Session()
        key = LLM_API_KEY if api_key is None else api_key
        if key:
            self.s.headers["Authorization"] = f"Bearer {key}"

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict | None = None,
        temperature: float = 0.2,
        max_tokens: int = 1500,
        gate_timeout_s: float | None = None,
    ) -> dict[str, Any]:
        gate = gate_for(self.base_url, self.slots)
        wait = LLM_QUEUE_TIMEOUT_S if gate_timeout_s is None else gate_timeout_s
        if not gate.acquire(timeout=wait):
            raise LLMBusy(f"Hệ thống đang bận (chờ LLM quá {wait:g} giây)")
        try:
            body: dict[str, Any] = {
                "model": self.model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "chat_template_kwargs": {"enable_thinking": LLM_THINKING},
            }
            if tools:
                body["tools"] = tools
                if tool_choice:
                    body["tool_choice"] = tool_choice

            t0 = time.perf_counter()
            r = self.s.post(
                f"{self.base_url}/chat/completions",
                json=body,
                timeout=LLM_TIMEOUT_S,
            )
            if r.status_code >= 400:
                raise RuntimeError(f"LLM HTTP {r.status_code}: {r.text[:400]}")
            res = r.json()
            return res["choices"][0]["message"]
        finally:
            gate.release()
