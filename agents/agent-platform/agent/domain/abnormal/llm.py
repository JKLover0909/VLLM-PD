"""Client kết nối tới local LLM Runtime (Qwen3.5-9B trên llama-server port 8998)."""
from __future__ import annotations

import json
import time
from typing import Any
import requests

from agent_core.llm import LLMBusy, gate_for, parse_completion

from . import config


class LLMClient:
    def __init__(self, base_url: str | None = None, model: str | None = None):
        self.base_url = (base_url or config.LLM_BASE_URL).rstrip("/")
        self.model = model or config.LLM_MODEL
        self.s = requests.Session()
        if config.LLM_API_KEY:
            self.s.headers["Authorization"] = f"Bearer {config.LLM_API_KEY}"

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict | None = None,
        temperature: float = 0.2,
        max_tokens: int = 1500,
    ) -> dict[str, Any]:
        """Gọi OpenAI-compatible chat completion."""
        gate = gate_for(self.base_url, config.LLM_SLOTS)
        if not gate.acquire(timeout=config.LLM_QUEUE_TIMEOUT_S):
            raise LLMBusy(f"Hệ thống đang bận (chờ LLM quá {config.LLM_QUEUE_TIMEOUT_S:g} giây)")
        try:
            url = f"{self.base_url}/chat/completions"
            body: dict[str, Any] = {
                "model": self.model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "stream": False,
                "chat_template_kwargs": {"enable_thinking": config.LLM_THINKING},
            }
            if tools:
                body["tools"] = tools
                if tool_choice:
                    body["tool_choice"] = tool_choice

            t0 = time.perf_counter()
            r = self.s.post(url, json=body, timeout=config.LLM_TIMEOUT_S)
            r.raise_for_status()
            try:
                res = r.json()
            except ValueError:                      # gateway appended extra data
                res = parse_completion(r.text)
            choice = res["choices"][0]
            return choice["message"]
        finally:
            gate.release()
