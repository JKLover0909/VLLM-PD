"""Agent API v1 — hợp đồng chuẩn cho đội Frontend (`/agent/v1`).

`{id}` trong đường dẫn là `conversation_id`; server ghép `"{username}:{id}"` từ JWT
đảm bảo bảo mật và cô lập dữ liệu giữa các người dùng.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
from contextlib import contextmanager
from typing import AsyncIterator, Iterator, Literal, Optional

import anyio
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, StreamingResponse
from pydantic import BaseModel, field_validator
from starlette.concurrency import run_in_threadpool

import deps
from domain.abnormal import domain
from domain.abnormal.client import AbnormalApiError, AbnormalAuthError
from domain.abnormal.insight import build_digest, render_markdown, render_html
from domain.abnormal.service import ThreadBusy
from agent_core.llm import LLMBusy

router = APIRouter(prefix="/agent/v1", tags=["Agent API v1"])


class ThreadIn(BaseModel):
    title: Optional[str] = None


class ThreadRenameIn(BaseModel):
    title: str

    @field_validator("title")
    @classmethod
    def _check_title(cls, v: str) -> str:
        s = (v or "").strip()
        if not s:
            raise ValueError("Tiêu đề không được để trống")
        if len(s) > 60:
            raise ValueError("Tiêu đề không quá 60 ký tự")
        return s


class MessageIn(BaseModel):
    message: str
    page: Optional[str] = None
    machine_id: Optional[str] = None
    form_id: Optional[str] = None
    category: Optional[str] = "Q0202-06"
    via: Optional[str] = None


class DecisionIn(BaseModel):
    thread_id: str


class FeedbackIn(BaseModel):
    thread_id: str
    message_id: str
    score: Literal[1, -1]
    comment: Optional[str] = None


def _full_id(client, conversation_id: str) -> str:
    username = getattr(client, "username", "viewer")
    return f"{username}:{conversation_id}"


def _conversation_id(thread_id: str) -> str:
    return thread_id.split(":", 1)[1] if ":" in thread_id else thread_id


def _valid_pending(items: Optional[list[dict]]) -> list[dict]:
    """GET thread chỉ trả các thẻ còn hạn."""
    now = dt.datetime.now()
    out = []
    for preview in items or []:
        exp = preview.get("expires_at")
        if not exp:
            out.append(preview)
            continue
        try:
            if dt.datetime.fromisoformat(str(exp)) > now:
                out.append(preview)
        except (TypeError, ValueError):
            out.append(preview)
    return out


def _thread_or_404(thread_id: str) -> dict:
    try:
        return deps.SVC.get_thread(thread_id)
    except KeyError as exc:
        raise HTTPException(404, f"Không tìm thấy hội thoại {thread_id}") from exc


@contextmanager
def _api_errors(key: str):
    """Ánh xạ lỗi nghiệp vụ sang mã HTTP tương ứng."""
    try:
        yield
    except HTTPException:
        raise
    except ThreadBusy as exc:
        raise HTTPException(409, "THREAD_BUSY") from exc
    except LLMBusy as exc:
        raise HTTPException(503, "LLM_BUSY") from exc
    except AbnormalAuthError:
        deps.CLIENTS.pop(key, None)
        raise
    except AbnormalApiError as exc:
        raise HTTPException(502, f"Lỗi gọi hệ thống MES: {exc}") from exc
    except KeyError as exc:
        raise HTTPException(404, f"Không tìm thấy: {exc}") from exc
    except Exception as exc:
        raise HTTPException(500, f"Lỗi hệ thống: {exc}") from exc


@router.get("/health", summary="Kiểm tra tình trạng Agent",
            description="Không cần JWT. Trả phiên bản mã đang chạy và engine (graph).")
def health():
    import server
    return {
        "ok": True,
        "version": getattr(server, "VERSION", "1.0.0"),
        "engine": deps.SVC.engine,
    }


@router.post("/threads", summary="Tạo hội thoại mới",
             description="Tạo hội thoại thuộc người dùng trong JWT. Trả thread_id để dùng ở các bước sau.")
def create_thread(body: Optional[ThreadIn] = None,
                  auth: tuple = Depends(deps.current_client)):
    key, client = auth
    with _api_errors(key):
        full = deps.SVC.create_thread(getattr(client, "username", "viewer"), (body or ThreadIn()).title)
    return {"thread_id": _conversation_id(full)}


@router.get("/threads", summary="Danh sách hội thoại",
            description="Trả danh sách hội thoại của người dùng trong JWT, sắp xếp theo thời gian cập nhật.")
def list_threads(auth: tuple = Depends(deps.current_client)):
    key, client = auth
    with _api_errors(key):
        rows = deps.SVC.list_threads(getattr(client, "username", "viewer"))
    return {"threads": [{**row, "thread_id": _conversation_id(row["thread_id"])} for row in rows]}


@router.get("/threads/{id}", summary="Xem một hội thoại",
            description="Trả lịch sử tin nhắn và các thao tác chờ còn hiệu lực.")
def get_thread(id: str, auth: tuple = Depends(deps.current_client)):
    key, client = auth
    full = _full_id(client, id)
    with _api_errors(key):
        state = _thread_or_404(full)
        rows = deps.SVC.list_threads(getattr(client, "username", "viewer"))
    title = next((row["title"] for row in rows if row["thread_id"] == full), "")
    return {
        "thread_id": id,
        "title": title,
        "messages": state["messages"],
        "pending": _valid_pending(state.get("pending")),
    }


@router.patch("/threads/{id}", summary="Đổi tên hội thoại",
              description="Đổi tên hội thoại thuộc người dùng trong JWT. "
                          "Tiêu đề không quá 60 ký tự và không rỗng. "
                          "Hội thoại của người khác hoặc không tồn tại trả 404.")
def rename_thread(id: str, body: ThreadRenameIn,
                  auth: tuple = Depends(deps.current_client)):
    key, client = auth
    full = _full_id(client, id)
    with _api_errors(key):
        _thread_or_404(full)
        deps.SVC.update_thread_title(full, body.title)
    return {"ok": True}


@router.delete("/threads/{id}", summary="Xoá hội thoại",
               description="Xoá vĩnh viễn hội thoại và các dữ liệu liên quan. "
                           "Hội thoại của người khác hoặc không tồn tại trả 404. "
                           "Đang xử lý trả 409 THREAD_BUSY.")
def delete_thread(id: str, auth: tuple = Depends(deps.current_client)):
    key, client = auth
    full = _full_id(client, id)
    with _api_errors(key):
        _thread_or_404(full)
        deps.SVC.delete_thread(full)
    return {"ok": True}


@router.post("/threads/{id}/messages", summary="Gửi câu hỏi",
             description="Hỏi agent trong hội thoại đã tạo. Trả câu trả lời, message_id, tool_steps, steps và pills.")
def post_message(id: str, body: MessageIn,
                 auth: tuple = Depends(deps.current_client)):
    key, client = auth
    full = _full_id(client, id)
    with _api_errors(key):
        _thread_or_404(full)
        out = deps.SVC.ask(
            client=client,
            thread_id=full,
            message=body.message,
            form_id=body.form_id,
            category=body.category or "Q0202-06",
            page=body.page,
            machine_id=body.machine_id,
        )
    tool_steps = [
        {"tool": call.get("tool"), "args": call.get("args") or {}, "error": call.get("error")}
        for call in out.get("tool_calls") or []
    ]
    return {
        "answer": out.get("answer") or "",
        "message_id": out.get("message_id") or "",
        "pending": out.get("pending") or [],
        "tool_steps": tool_steps,
        "steps": out.get("steps") or [],
        "pills": out.get("pills") or [],
        "nav": out.get("nav"),
        "direct_url": out.get("direct_url"),
        "clarify": out.get("clarify") or [],
        "warnings": [],
    }


def _sse(events: Iterator[dict], key: str):
    """Đóng gói iterator sự kiện thành chuẩn SSE (text/event-stream)."""
    for event in events:
        if event.get("type") == "error" and event.get("code") == "MSM_AUTH":
            deps.CLIENTS.pop(key, None)
        yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"


async def _sse_until_disconnect(events: Iterator[dict], key: str, full: str) -> AsyncIterator[str]:
    """Đẩy SSE trong worker thread; client ngắt kết nối thì dừng lượt ngay lập tức.

    StreamingResponse hủy generator khi client rời đi (ASGI spec < 2.4, uvicorn gửi 2.3).
    ``abandon_on_cancel`` cho lệnh hủy đổ vào lúc thread còn chờ sự kiện tiếp theo,
    nên ``finally`` kịp gọi stop() trước khi LLM trả lời xong.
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


@router.post("/threads/{id}/messages/stream", summary="Gửi câu hỏi (stream tiến trình)",
             description="Trả text/event-stream; mỗi dòng data: <json> là một sự kiện tiến trình.")
def post_message_stream(id: str, body: MessageIn,
                        auth: tuple = Depends(deps.current_client)):
    key, client = auth
    full = _full_id(client, id)
    with _api_errors(key):
        _thread_or_404(full)
        events = deps.SVC.ask_stream(
            client,
            full,
            body.message,
            form_id=body.form_id,
            category=body.category or "Q0202-06",
            page=body.page,
            machine_id=body.machine_id,
        )
    return StreamingResponse(
        _sse_until_disconnect(events, key, full),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post("/threads/{id}/stop", summary="Dừng câu trả lời đang sinh")
def stop_thread(id: str, auth: tuple = Depends(deps.current_client)):
    key, client = auth
    full = _full_id(client, id)
    with _api_errors(key):
        _thread_or_404(full)
        deps.SVC.stop(full)
    return {"ok": True}


@router.post("/threads/{id}/uploads", summary="Tải file đính kèm",
             description="Upload file đính kèm (PDF, ảnh) phục vụ trao đổi với agent.")
async def upload(id: str, file: UploadFile = File(...),
                 auth: tuple = Depends(deps.current_client)):
    key, client = auth
    full = _full_id(client, id)
    with _api_errors(key):
        _thread_or_404(full)

    name = file.filename or "file"
    if not deps.valid_upload_type(name, file.content_type):
        raise HTTPException(415, "Chỉ nhận PDF / PNG / JPG / WEBP")
    data = await file.read(deps.MAX_UPLOAD + 1)
    if len(data) > deps.MAX_UPLOAD:
        raise HTTPException(413, "File quá 20MB")

    with _api_errors(key):
        url = await run_in_threadpool(
            client.upload, name, data, file.content_type or "application/octet-stream"
        )
        await run_in_threadpool(
            deps.SVC.add_upload, client, full, name, url, data, file.content_type
        )
    return {"file_id": hashlib.sha256(data).hexdigest()[:16], "name": name, "url": url}


@router.post("/actions/{action_id}/confirm", summary="Xác nhận thao tác ghi",
             description="Xác nhận thực hiện thao tác đang chờ duyệt.")
def confirm(action_id: str, body: DecisionIn,
            auth: tuple = Depends(deps.current_client)):
    key, client = auth
    full = _full_id(client, body.thread_id)
    with _api_errors(key):
        _thread_or_404(full)
        out = deps.SVC.confirm(client, full, action_id)
    if out is None:
        raise HTTPException(404, "Thao tác không tồn tại hoặc đã được xử lý rồi")

    details = out.get("result") or {}
    error = details.get("error")
    if error == "EXPIRED":
        raise HTTPException(410, "EXPIRED")
    return {
        "answer": out.get("answer") or "",
        "result": {
            "ok": bool(details.get("ok")),
            "verified": bool((details.get("verification") or {}).get("ok")),
            "details": details,
        },
        "pending": [],
    }


@router.post("/actions/{action_id}/cancel", summary="Hủy thao tác ghi",
             description="Hủy bỏ một thao tác đang chờ duyệt.")
def cancel(action_id: str, body: DecisionIn,
           auth: tuple = Depends(deps.current_client)):
    key, client = auth
    full = _full_id(client, body.thread_id)
    with _api_errors(key):
        _thread_or_404(full)
        ok = deps.SVC.cancel(client, full, action_id)
    if not ok:
        raise HTTPException(404, "Thao tác không tồn tại hoặc đã được xử lý rồi")
    return {"ok": True}


@router.get("/digest", summary="Bản tin tổng hợp tình hình sự cố",
            description="Bản tin live từ hệ thống. format là json (mặc định), md hoặc html.")
def get_digest(format: str = "json", auth: tuple = Depends(deps.current_client)):
    key, client = auth
    with _api_errors(key):
        data = build_digest(client)
    fmt = (format or "json").lower()
    if fmt == "md":
        return PlainTextResponse(render_markdown(data), media_type="text/markdown; charset=utf-8")
    if fmt == "html":
        return HTMLResponse(render_html(data))
    if fmt != "json":
        raise HTTPException(400, "format phải là json, md hoặc html")
    return JSONResponse(data)


@router.post("/feedback", summary="Gửi góp ý cho câu trả lời",
             description="score chỉ nhận 1 hoặc -1. message_id lấy từ câu trả lời của agent.")
def post_feedback(body: FeedbackIn, auth: tuple = Depends(deps.current_client)):
    key, client = auth
    full = _full_id(client, body.thread_id)
    with _api_errors(key):
        _thread_or_404(full)
        deps.SVC.feedback(
            username=getattr(client, "username", "viewer"),
            thread_id=full,
            message_id=body.message_id,
            score=body.score,
            comment=body.comment,
        )
    return {"ok": True}
