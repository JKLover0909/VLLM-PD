"""Agent API v1 for MMS Agent (/agent/v1).

Upstream SSE thread layer for the Meibook backend proxy (no auth, design Q8).
"""
from __future__ import annotations

import json
import os
import uuid
from typing import AsyncIterator, Iterator

import anyio
from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

import deps
from domain.mms.service import ThreadBusy

router = APIRouter(prefix="/agent/v1", tags=["MMS Agent API v1"])


class ThreadIn(BaseModel):
    title: str | None = None


class MessageIn(BaseModel):
    message: str = Field(..., min_length=1)
    ui_language: str | None = None
    language: str | None = None


def _tid(tid: str) -> str:
    clean = (tid or "").strip()
    if not clean or len(clean) > 128:
        raise HTTPException(400, "thread_id không hợp lệ")
    return clean


@router.get("/health", summary="Kiểm tra tình trạng MMS Agent")
def health() -> dict:
    return {
        "ok": True,
        "service": "mms-agent",
        "domain": "mms",
        "engine": "graph",
        "data_configured": bool(os.getenv("MMS_VIEW_API_URL")),
    }


@router.post("/threads", summary="Tạo hội thoại mới")
def create_thread(body: ThreadIn | None = None) -> dict:
    return {"thread_id": uuid.uuid4().hex[:16]}


def _sse(events: Iterator[dict]):
    for event in events:
        yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"


async def _sse_until_disconnect(events: Iterator[dict], full: str) -> AsyncIterator[str]:
    """Pull SSE chunks in a worker thread; a client disconnect stops the turn at once.

    StreamingResponse cancels this generator when the client leaves (ASGI spec < 2.4,
    uvicorn sends 2.3). ``abandon_on_cancel`` lets the cancel land while the thread still
    waits for the next event, so ``finally`` stops the turn before the LLM returns.
    """
    chunks = _sse(events)
    finished = False
    try:
        while True:
            chunk = await anyio.to_thread.run_sync(next, chunks, None, abandon_on_cancel=True)
            if chunk is None:
                finished = True
                return
            yield chunk
    finally:
        if not finished:
            deps.SVC.stop(full)


@router.post("/threads/{id}/messages/stream", summary="Gửi tin nhắn stream")
def post_message_stream(id: str, body: MessageIn):
    tid = _tid(id)
    try:
        events = deps.SVC.ask_stream(
            tid, body.message, ui_language=body.ui_language or body.language
        )
    except ThreadBusy as exc:
        raise HTTPException(409, "THREAD_BUSY") from exc

    return StreamingResponse(
        _sse_until_disconnect(events, tid),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post("/threads/{id}/stop", summary="Dừng câu trả lời đang sinh")
def stop_thread(id: str) -> dict:
    deps.SVC.stop(_tid(id))
    return {"ok": True}
