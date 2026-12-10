"""
title: Meibook
author: Meibook team
version: 0.1.0
description: Chat with Meibook (HR/MKAC, MES, WMS, CCTVAI, QA, Research) from
  Open WebUI. Each Meibook mode appears as one model; requests go to the
  Meibook API (POST /query/stream) and its SSE events are mapped to Open WebUI
  status, text and citation events. Meibook itself is unchanged.
requirements: httpx
"""

# Install: Open WebUI > Admin Panel > Functions > "+" > paste this file.
# Admin Valves: MEIBOOK_API_URL (reachable from the Open WebUI container).
# User Valves: EMPLOYEE_ID (Meibook access gate; guest 000000 cannot use QA),
#              LANGUAGE (vi | ja).

import json
import uuid
from typing import Any, AsyncIterator, Awaitable, Callable, Optional

import httpx
from pydantic import BaseModel, Field

# Stable namespace so one Open WebUI chat always maps to the same Meibook
# session UUID (Meibook only validates the format for non-upload modes).
SESSION_NAMESPACE = uuid.UUID("5f0b6a1e-3c1d-4c55-9a52-6d1e0f1b7a10")

BASE_MODES = [
    ("mkac", "Hành chính nhân sự (MKAC)"),
    ("mes", "Quản lý sản xuất (MES)"),
    ("wms", "Quản lý kho (WMS)"),
    ("cctvai", "Camera AI (CCTVAI)"),
    ("qa", "Quản lý chất lượng (QA)"),
]

STAGE_LABELS = {
    "tool_start": "Đang chạy công cụ",
    "tool_result": "Công cụ đã trả kết quả",
    "agent_plan": "Đang lập kế hoạch",
}

Emitter = Optional[Callable[[dict], Awaitable[None]]]


def message_text(content: Any) -> str:
    """Open WebUI content is a string or a list of parts; keep the text only."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, dict) and part.get("type") == "text":
                parts.append(str(part.get("text") or ""))
            elif isinstance(part, str):
                parts.append(part)
        return "\n".join(p for p in parts if p)
    return ""


def split_messages(messages: list) -> tuple[str, list[dict]]:
    """Return (latest user question, prior user/assistant turns as history)."""
    turns = [
        {"role": m.get("role"), "content": message_text(m.get("content")).strip()}
        for m in messages or []
        if isinstance(m, dict) and m.get("role") in ("user", "assistant")
    ]
    turns = [t for t in turns if t["content"]]
    question = ""
    while turns:
        last = turns.pop()
        if last["role"] == "user":
            question = last["content"]
            break
    return question, turns


def parse_model(model_id: str) -> tuple[str, Optional[str]]:
    """'meibook.research__accounting' -> ('research', 'accounting')."""
    sub = model_id.split(".", 1)[1] if "." in model_id else model_id
    if sub.startswith("research__"):
        return "research", sub[len("research__"):] or None
    return sub, None


def session_for(chat_id: Optional[str], fallback: Optional[str]) -> str:
    seed = chat_id or fallback or str(uuid.uuid4())
    return str(uuid.uuid5(SESSION_NAMESPACE, seed))


def source_event(src: dict, index: int) -> dict:
    """Map one Meibook source item to an Open WebUI citation event."""
    title = src.get("title") or src.get("file") or f"Nguồn {index}"
    page = src.get("page")
    label = f"{title} (trang {page})" if page else str(title)
    meta = {"source": label, "name": label}
    if src.get("url"):
        meta["url"] = src["url"]
        meta["source"] = src["url"]
    return {
        "type": "source",
        "data": {
            "source": {"name": label, "id": f"meibook-src-{index}"},
            "document": [str(src.get("preview") or "")],
            "metadata": [meta],
        },
    }


class Pipe:
    class Valves(BaseModel):
        MEIBOOK_API_URL: str = Field(
            default="http://meibook-web-dev:8001",
            description="Meibook API base URL as seen from the Open WebUI container.",
        )
        MEIBOOK_PUBLIC_URL: str = Field(
            default="",
            description="Optional Meibook URL users can open (for report links).",
        )
        REQUEST_TIMEOUT: int = Field(default=300, description="Seconds per answer.")
        SHOW_RESEARCH_TOPICS: bool = Field(
            default=True, description="List one model per Research topic."
        )

    class UserValves(BaseModel):
        EMPLOYEE_ID: str = Field(
            default="000000",
            description="Mã nhân viên Meibook (000000 = khách, không dùng được QA).",
        )
        LANGUAGE: str = Field(default="vi", description="vi hoặc ja")

    def __init__(self):
        self.valves = self.Valves()

    def _base(self) -> str:
        return self.valves.MEIBOOK_API_URL.rstrip("/")

    async def pipes(self) -> list[dict]:
        models = [{"id": mode, "name": f"Meibook · {label}"} for mode, label in BASE_MODES]
        if not self.valves.SHOW_RESEARCH_TOPICS:
            return models
        try:
            async with httpx.AsyncClient(timeout=10) as client:
                r = await client.get(f"{self._base()}/research/topics")
                r.raise_for_status()
                for topic in r.json().get("topics", []):
                    if topic.get("ready") is False:
                        continue
                    models.append(
                        {
                            "id": f"research__{topic['id']}",
                            "name": f"Meibook · Nghiên cứu: {topic.get('label_vi') or topic['id']}",
                        }
                    )
        except Exception:
            # Meibook unreachable: still list the base modes so the admin sees them.
            pass
        return models

    async def pipe(
        self,
        body: dict,
        __user__: Optional[dict] = None,
        __event_emitter__: Emitter = None,
        __chat_id__: Optional[str] = None,
        __task__: Optional[str] = None,
    ):
        # Open WebUI background tasks (titles, tags, follow-ups) must not reach
        # Meibook: they would spend the Meibook rate limit and model time.
        if __task__:
            return ""

        mode, topic = parse_model(str(body.get("model", "")))
        question, history = split_messages(body.get("messages", []))
        if not question:
            return "Không có câu hỏi."

        user_valves = (__user__ or {}).get("valves")
        employee_id = getattr(user_valves, "EMPLOYEE_ID", "000000") or "000000"
        language = getattr(user_valves, "LANGUAGE", "vi")
        language = language if language in ("vi", "ja") else "vi"

        payload = {
            "session_id": session_for(__chat_id__, (__user__ or {}).get("id")),
            "question": question,
            "stream": True,
            "mode": mode,
            "ui_language": language,
            "employee_id": employee_id,
            "conversation_context": history,
        }
        if mode == "research":
            payload["research_scope"] = "topic"
            payload["research_topic"] = topic
        if mode == "qa":
            payload["qa_reset_context"] = not history

        return self._stream(payload, __event_emitter__)

    async def _emit(self, emitter: Emitter, event: dict) -> None:
        if emitter:
            await emitter(event)

    async def _status(self, emitter: Emitter, text: str, done: bool = False) -> None:
        await self._emit(emitter, {"type": "status", "data": {"description": text, "done": done}})

    async def _stream(self, payload: dict, emitter: Emitter) -> AsyncIterator[str]:
        url = f"{self._base()}/query/stream"
        timeout = httpx.Timeout(self.valves.REQUEST_TIMEOUT, connect=10)
        await self._status(emitter, "Đang gửi câu hỏi tới Meibook…")
        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                async with client.stream("POST", url, json=payload) as r:
                    if r.status_code != 200:
                        detail = (await r.aread()).decode(errors="replace")
                        await self._status(emitter, "Meibook báo lỗi", done=True)
                        yield f"\n\n**Meibook từ chối yêu cầu (HTTP {r.status_code}).** {_error_text(detail)}"
                        return
                    async for line in r.aiter_lines():
                        if not line.startswith("data:"):
                            continue
                        try:
                            event = json.loads(line[5:].strip())
                        except json.JSONDecodeError:
                            continue
                        async for chunk in self._handle(event, emitter):
                            yield chunk
                        if event.get("type") == "done":
                            break
        except httpx.HTTPError as exc:
            await self._status(emitter, "Không kết nối được Meibook", done=True)
            yield f"\n\n**Không kết nối được Meibook:** {type(exc).__name__}"
            return
        await self._status(emitter, "Hoàn tất", done=True)

    async def _handle(self, event: dict, emitter: Emitter) -> AsyncIterator[str]:
        kind = event.get("type")
        if kind == "token":
            text = event.get("content") or ""
            if text:
                yield text
        elif kind == "replace":
            await self._emit(emitter, {"type": "replace", "data": {"content": event.get("content") or ""}})
        elif kind == "status":
            if event.get("message"):
                await self._status(emitter, str(event["message"]))
        elif kind in STAGE_LABELS:
            detail = event.get("title") or event.get("tool") or event.get("name") or ""
            await self._status(emitter, f"{STAGE_LABELS[kind]} {detail}".strip())
        elif kind == "sources":
            for i, src in enumerate(event.get("sources") or [], start=1):
                if isinstance(src, dict):
                    await self._emit(emitter, source_event(src, i))
        elif kind == "artifact":
            link = self._artifact_link(event.get("artifact") or {})
            if link:
                yield link
        elif kind == "error":
            yield f"\n\n**Lỗi từ Meibook:** {event.get('message') or event.get('error') or ''}"
        # meta, citations, agent_done, done: nothing to render.

    def _artifact_link(self, artifact: dict) -> str:
        report_id = artifact.get("id") or artifact.get("report_id")
        base = self.valves.MEIBOOK_PUBLIC_URL.rstrip("/")
        if not report_id or not base:
            return ""
        title = artifact.get("title") or "Báo cáo"
        return f"\n\n[{title}]({base}/reports/{report_id})"


def _error_text(detail: str) -> str:
    try:
        data = json.loads(detail)
    except json.JSONDecodeError:
        return detail[:200]
    inner = data.get("detail", data)
    if isinstance(inner, dict):
        return str(inner.get("message") or inner.get("code") or "")[:200]
    return str(inner)[:200]
