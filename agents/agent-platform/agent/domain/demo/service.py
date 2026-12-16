"""Demo service: trả lời chào cố định, không gọi mạng, không gọi LLM."""
from __future__ import annotations

GREETING = "Xin chào từ Demo Agent!"


class DemoService:
    def __init__(self, greeting: str = GREETING, **_ignored) -> None:
        self.greeting = greeting

    def ask(self, thread_id: str, message: str) -> dict:
        return {
            "thread_id": thread_id,
            "message": message,
            "answer": f"{self.greeting} {message}",
        }
