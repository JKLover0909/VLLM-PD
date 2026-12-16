"""Agent API v1 for 5M1E Agent (/agent/v1)."""
from __future__ import annotations

import json
import uuid
from typing import AsyncIterator, Iterator

import anyio
from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

try:
    from . import deps
except ImportError:
    import deps
from domain.fivem1e.client import Fivem1eApiError, Fivem1eAuthError
from domain.fivem1e.service import ThreadBusy

router = APIRouter(prefix="/agent/v1", tags=["5M1E Agent API v1"])


class ThreadIn(BaseModel):
    title: str | None = None


class MessageIn(BaseModel):
    message: str = Field(..., min_length=1)


class LoginIn(BaseModel):
    username: str
    password: str


def _full_id(username: str, tid: str) -> str:
    """Server-side thread id: the caller's username plus the client's id; ':' is reserved."""
    clean_u = (username or "viewer").strip().lower()
    if ":" not in tid:
        return f"{clean_u}:{tid}"
    prefix, _, rest = tid.partition(":")
    if prefix == clean_u and rest and ":" not in rest:
        return tid
    raise HTTPException(400, "thread_id không hợp lệ")


@router.get("/health", summary="Kiểm tra tình trạng Agent 5M1E")
def health() -> dict:
    try:
        from . import server
    except ImportError:
        import server
    return {
        "ok": True,
        "service": "fivem1e-agent",
        "domain": "fivem1e",
        "version": getattr(server, "VERSION", "0.1"),
        "engine": "graph",
    }


@router.post("/threads", summary="Tạo hội thoại mới")
def create_thread(body: ThreadIn | None = None, auth: tuple = Depends(deps.current_client)) -> dict:
    key, client = auth
    tid = uuid.uuid4().hex[:16]
    return {"thread_id": tid}


def _sse(events: Iterator[dict], key: str):
    for event in events:
        if event.get("type") == "error" and event.get("code") == "AUTH":
            deps.CLIENTS.pop(key, None)
        yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"


async def _sse_until_disconnect(events: Iterator[dict], key: str, full: str) -> AsyncIterator[str]:
    """Pull SSE chunks in a worker thread; a client disconnect stops the turn at once.

    StreamingResponse cancels this generator when the client leaves (ASGI spec < 2.4,
    uvicorn sends 2.3). ``abandon_on_cancel`` lets the cancel land while the thread still
    waits for the next event, so ``finally`` stops the turn before the LLM returns.
    """
    chunks = _sse(events, key)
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
def post_message_stream(id: str, body: MessageIn, auth: tuple = Depends(deps.current_client)):
    key, client = auth
    full = _full_id(client.username, id)
    try:
        events = deps.SVC.ask_stream(client, full, body.message, views_delivered=True)
    except ThreadBusy as exc:
        raise HTTPException(409, "THREAD_BUSY") from exc
    except Fivem1eAuthError:
        deps.CLIENTS.pop(key, None)
        raise HTTPException(401, "Phiên đăng nhập 5M1E hết hạn")
    except Fivem1eApiError as exc:
        raise HTTPException(502, f"Lỗi backend 5M1E: {exc}") from exc

    return StreamingResponse(
        _sse_until_disconnect(events, key, full),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post("/threads/{id}/stop", summary="Dừng câu trả lời đang sinh")
def stop_thread(id: str, auth: tuple = Depends(deps.current_client)) -> dict:
    key, client = auth
    full = _full_id(client.username, id)
    deps.SVC.stop(full)
    return {"ok": True}
