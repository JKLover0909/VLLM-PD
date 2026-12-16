"""Agent API v1 — hợp đồng cho đội FE (`/agent/v1`).

`{id}` trong đường dẫn là `conversation_id`; server ghép `"{username}:{id}"` từ JWT
nên không thể chạm tới hội thoại của người khác.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import unicodedata
from contextlib import contextmanager
from typing import Literal

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, StreamingResponse
from pydantic import BaseModel, Field, field_validator
from starlette.concurrency import run_in_threadpool

import deps
import form_props
from domain.msm import rules as domain, forms
from domain.msm.client import MsmApiError, MsmAuthError
from domain.msm.insight import digest
from domain.msm.llm import LLMBusy
from domain.msm.service import ThreadBusy
from domain.msm.trace import log

router = APIRouter(prefix="/agent/v1", tags=["Agent API v1"])


class ThreadIn(BaseModel):
    title: str | None = None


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
    page: str | None = None
    machine_id: str | None = None

    @field_validator("page", "machine_id")
    @classmethod
    def _check_screen_fields(cls, v: str | None) -> str | None:
        if v is None:
            return None
        if len(v) > 120:
            raise ValueError("Tối đa 120 ký tự")
        if any(c in "[]\r\n  " or ord(c) < 32 or ord(c) == 127 or unicodedata.category(c).startswith("C")
               for c in v):
            raise ValueError("Không được chứa ký tự điều khiển, dấu xuống dòng hoặc ngoặc vuông")
        return v


class DecisionIn(BaseModel):
    thread_id: str


class FeedbackIn(BaseModel):
    thread_id: str
    message_id: str
    score: Literal[1, -1]
    comment: str | None = None


class FormIn(BaseModel):
    kind: str
    values: dict = Field(default_factory=dict)
    action_id: str | None = None


def _full_id(client, conversation_id: str) -> str:
    return f"{client.username}:{conversation_id}"


def _conversation_id(thread_id: str) -> str:
    return thread_id.split(":", 1)[1] if ":" in thread_id else thread_id


def _valid_pending(items: list[dict] | None) -> list[dict]:
    """GET thread chỉ trả thẻ còn hạn; thiếu/sai expires_at → để service quyết định khi bấm."""
    now, out = domain.now(), []
    for preview in items or []:
        try:
            if dt.datetime.fromisoformat(str(preview.get("expires_at"))) > now:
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
    """Map lỗi nghiệp vụ sang mã HTTP của hợp đồng; MsmAuthError xoá client cache."""
    try:
        yield
    except HTTPException:
        raise
    except ThreadBusy as exc:
        raise HTTPException(409, "THREAD_BUSY") from exc
    except LLMBusy as exc:
        raise HTTPException(503, "LLM_BUSY") from exc
    except MsmAuthError:
        deps.CLIENTS.pop(key, None)
        raise
    except MsmApiError as exc:
        raise HTTPException(502, f"Lỗi gọi hệ thống MSM: {exc}") from exc
    except KeyError as exc:
        raise HTTPException(404, f"Không tìm thấy: {exc}") from exc
    except Exception as exc:  # noqa: BLE001 — lỗi không lường trước của endpoint v1 → 500 INTERNAL
        log("api.unexpected", error=repr(exc)[:300])
        raise HTTPException(500, "INTERNAL") from exc


@router.get("/health", summary="Kiểm tra tình trạng Agent",
            description="Không cần JWT. Trả phiên bản mã đang chạy và engine (graph|legacy).")
def health():
    import server

    return {"ok": True, "version": server.VERSION, "engine": deps.SVC.engine}


@router.post("/threads", summary="Tạo hội thoại mới",
             description="Tạo hội thoại thuộc người dùng trong JWT. `title` không bắt buộc; "
                         "trả `thread_id` là conversation_id để dùng ở các endpoint sau.")
def create_thread(body: ThreadIn | None = None,
                  auth: tuple = Depends(deps.current_client)):
    key, client = auth          # (cache key, MsmClient) từ dependency threadpool (ISSUE-010)
    with _api_errors(key):
        full = deps.SVC.create_thread(client.username, (body or ThreadIn()).title)
    return {"thread_id": _conversation_id(full)}


@router.get("/threads", summary="Danh sách hội thoại",
            description="Chỉ trả hội thoại của người dùng trong JWT, mới cập nhật trước. "
                        "`thread_id` là conversation_id.")
def list_threads(auth: tuple = Depends(deps.current_client)):
    key, client = auth          # (cache key, MsmClient) từ dependency threadpool (ISSUE-010)
    with _api_errors(key):
        rows = deps.SVC.list_threads(client.username)
    return {"threads": [{**row, "thread_id": _conversation_id(row["thread_id"])}
                        for row in rows]}


@router.get("/threads/{id}", summary="Xem một hội thoại",
            description="Trả lịch sử tin nhắn và các thẻ chờ còn hiệu lực của hội thoại. "
                        "Hội thoại của người khác hoặc không tồn tại đều trả 404.")
def get_thread(id: str, auth: tuple = Depends(deps.current_client)):
    key, client = auth          # (cache key, MsmClient) từ dependency threadpool (ISSUE-010)
    full = _full_id(client, id)
    with _api_errors(key):
        state = _thread_or_404(full)
        rows = deps.SVC.list_threads(client.username)
    title = next((row["title"] for row in rows if row["thread_id"] == full), "")
    return {"thread_id": id, "title": title,
            "messages": state["messages"], "pending": _valid_pending(state["pending"])}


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
        deps.SVC.rename_thread(full, body.title)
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
             description="Hỏi agent trong hội thoại đã tạo. Trả câu trả lời, `message_id` để góp ý, "
                         "`pending` (thẻ cần xác nhận) và `tool_steps` đã dùng. "
                         "Thread đang xử lý câu trước → 409 THREAD_BUSY.")
def post_message(id: str, body: MessageIn,
                 auth: tuple = Depends(deps.current_client)):
    key, client = auth          # (cache key, MsmClient) từ dependency threadpool (ISSUE-010)
    full = _full_id(client, id)
    with _api_errors(key):
        _thread_or_404(full)
        out = deps.SVC.ask(client, full, body.message, body.page, body.machine_id)
    tool_steps = [{"tool": call.get("tool"), "args": call.get("args") or {},
                   "error": call.get("error")} for call in out.get("tool_calls") or []]
    return {"answer": out.get("answer") or "",
            "message_id": out.get("message_id") or "",
            "pending": out.get("pending") or [],
            "forms": [form_props.build(f) for f in out.get("forms") or []],
            "tool_steps": tool_steps,
            "clarify": out.get("clarify") or [],
            "warnings": []}


@router.post("/threads/{id}/forms", summary="Nộp hoặc sửa dữ liệu từ form")
def post_form(id: str, body: FormIn, auth: tuple = Depends(deps.current_client)):
    key, client = auth          # (cache key, MsmClient) từ dependency threadpool (ISSUE-010)
    full = _full_id(client, id)
    with _api_errors(key):
        _thread_or_404(full)
        if not body.action_id and body.kind not in forms.FORM_KINDS:
            raise HTTPException(422, "Loại form không hợp lệ.")
        try:
            if body.action_id:
                res = deps.SVC.revise(client, full, body.action_id, body.values)
            else:
                res = deps.SVC.propose(client, full, body.kind, body.values)
        except ThreadBusy:
            raise HTTPException(409, "Hội thoại đang bận xử lý.")
        except MsmAuthError:
            deps.CLIENTS.pop(key, None)
            raise HTTPException(401, "Phiên đăng nhập hết hạn.")
        except MsmApiError as exc:
            raise HTTPException(502, str(exc))
        except KeyError:
            raise HTTPException(404, "Thẻ thao tác không tồn tại.")
        except ValueError as exc:
            raise HTTPException(422, str(exc))
    if "errors" in res:
        raise HTTPException(422, detail={"message": "Dữ liệu không hợp lệ", "errors": res["errors"]})
    if "error" in res:
        code = res["error"]
        if code == "BAD_ARGS":
            raise HTTPException(422, detail={"message": res.get("message") or "Tham số không hợp lệ.", "errors": {"_form": res.get("message") or "Tham số không hợp lệ."}})
        if code == "FORBIDDEN":
            raise HTTPException(403, res.get("message") or "Không có quyền thực hiện.")
        if code in ("NOT_EDITABLE", "UNSUPPORTED"):
            raise HTTPException(409, res.get("message") or "Thao tác không hỗ trợ sửa qua form.")
        if code == "NOT_FOUND":
            raise HTTPException(404, res.get("message") or "Không tìm thấy đối tượng.")
        if code == "API":
            raise HTTPException(502, res.get("message") or "Lỗi backend MSM.")
        raise HTTPException(500, res.get("message") or "Lỗi hệ thống.")
    return {"pending": res["pending"]}


def _sse(events, key: str):
    """Bọc iterator sự kiện thành SSE; lỗi xác thực MSM giữa stream → xoá client cache."""
    for event in events:
        if event.get("type") == "error" and event.get("code") == "MSM_AUTH":
            deps.CLIENTS.pop(key, None)
        yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"


@router.post("/threads/{id}/messages/stream", summary="Gửi câu hỏi (stream tiến trình)",
             description="Như `POST /messages` nhưng trả `text/event-stream`; mỗi dòng `data: <json>` "
                         "là một sự kiện `plan|queued|llm_wait|tool_start|tool_end|answer|error|done`. "
                         "Thread đang xử lý câu trước → 409 THREAD_BUSY trước khi bắt đầu stream.")
def post_message_stream(id: str, body: MessageIn,
                        auth: tuple = Depends(deps.current_client)):
    key, client = auth          # (cache key, MsmClient) từ dependency threadpool (ISSUE-010)
    full = _full_id(client, id)
    with _api_errors(key):
        _thread_or_404(full)
        events = deps.SVC.ask_stream(client, full, body.message, body.page, body.machine_id)
    return StreamingResponse(_sse(events, key), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@router.post("/threads/{id}/stop", summary="Dừng câu trả lời đang sinh",
             description="Bật cờ huỷ của lượt đang chạy. Không huỷ thao tác ghi đã xác nhận.")
def stop_thread(id: str, auth: tuple = Depends(deps.current_client)):
    key, client = auth
    full = _full_id(client, id)
    with _api_errors(key):
        _thread_or_404(full)
        deps.SVC.stop(full)
    return {"ok": True}

@router.post("/threads/{id}/uploads", summary="Tải file đính kèm",
             description="Multipart `file` (PDF/PNG/JPG/WEBP, tối đa 20 MB). File được gửi lên MSM "
                         "bằng JWT người dùng và ghi nhận cho thao tác kế tiếp. Sai loại → 415, quá lớn → 413.")
async def upload(id: str, file: UploadFile = File(...),
                 auth: tuple = Depends(deps.current_client)):
    key, client = auth          # (cache key, MsmClient) từ dependency threadpool (ISSUE-010)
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
        # client.upload và add_upload đều blocking → không giữ event loop của FastAPI.
        url = await run_in_threadpool(client.upload, name, data,
                                      file.content_type or "application/octet-stream")
        await run_in_threadpool(deps.SVC.add_upload, client, full, name, url, data,
                                file.content_type)
    return {"file_id": hashlib.sha256(data).hexdigest()[:16], "name": name, "url": url}


@router.post("/actions/{action_id}/confirm", summary="Xác nhận thao tác ghi",
             description="Thực thi thẻ chờ sau khi soạn lại trên dữ liệu mới nhất. "
                         "Dữ liệu đổi → 409 CHANGED kèm thẻ mới; hết hạn → 410 EXPIRED; "
                         "MSM lỗi → 502 và thẻ vẫn còn; STALE → 200 với `result.ok=false`.")
def confirm(action_id: str, body: DecisionIn,
            auth: tuple = Depends(deps.current_client)):
    key, client = auth          # (cache key, MsmClient) từ dependency threadpool (ISSUE-010)
    full = _full_id(client, body.thread_id)
    with _api_errors(key):
        _thread_or_404(full)
        out = deps.SVC.confirm(client, full, action_id)
    if out is None:
        raise HTTPException(404, "Thao tác không tồn tại hoặc đã được xử lý rồi")

    details = out.get("result") or {}
    error = details.get("error")
    pending = [details["pending"]] if error == "CHANGED" and details.get("pending") else []
    result = {"ok": bool(details.get("ok")),
              "verified": bool((details.get("verification") or {}).get("ok")),
              "details": details}
    payload = {"answer": out.get("answer") or "", "result": result, "pending": pending}
    if error == "EXPIRED":
        raise HTTPException(410, "EXPIRED")
    if error == "API":
        raise HTTPException(502, details.get("message") or "Lỗi gọi hệ thống MSM")
    if error == "CHANGED":
        return JSONResponse(status_code=409, content={"detail": "CHANGED", **payload})
    return payload


@router.post("/actions/{action_id}/cancel", summary="Huỷ thao tác ghi",
             description="Xoá thẻ chờ, không ghi gì. Thẻ không tồn tại/không phải của mình → 404.")
def cancel(action_id: str, body: DecisionIn,
           auth: tuple = Depends(deps.current_client)):
    key, client = auth          # (cache key, MsmClient) từ dependency threadpool (ISSUE-010)
    full = _full_id(client, body.thread_id)
    with _api_errors(key):
        _thread_or_404(full)
        ok = deps.SVC.cancel(client, full, action_id)
    if not ok:
        raise HTTPException(404, "Thao tác không tồn tại hoặc đã được xử lý rồi")
    return {"ok": True}


@router.get("/digest", summary="Bản tin buổi sáng",
            description="Bản tin live từ MSM. `pic` bỏ trống = tài khoản hiện tại; admin = toàn bộ. "
                        "`format` là json (mặc định), md hoặc html.")
def get_digest(pic: str | None = None, format: str = "json",
               auth: tuple = Depends(deps.current_client)):
    key, client = auth          # (cache key, MsmClient) từ dependency threadpool (ISSUE-010)
    with _api_errors(key):
        data = digest.build_digest(client, pic or None)
    fmt = (format or "json").lower()
    if fmt == "md":
        return PlainTextResponse(digest.render_markdown(data),
                                 media_type="text/markdown; charset=utf-8")
    if fmt == "html":
        return HTMLResponse(digest.render_html(data))
    if fmt != "json":
        raise HTTPException(400, "format phải là json, md hoặc html")
    return JSONResponse(data)


@router.post("/feedback", summary="Gửi góp ý cho câu trả lời",
             description="`score` chỉ nhận 1 hoặc -1 (khác → 422). `message_id` lấy từ câu trả lời; "
                         "không tồn tại/không phải của mình → 404.")
def post_feedback(body: FeedbackIn, auth: tuple = Depends(deps.current_client)):
    key, client = auth          # (cache key, MsmClient) từ dependency threadpool (ISSUE-010)
    full = _full_id(client, body.thread_id)
    with _api_errors(key):
        _thread_or_404(full)
        deps.SVC.feedback(client.username, full, body.message_id, body.score, body.comment)
    return {"ok": True}


@router.get("/lookup", summary="Gợi ý danh mục (users, departments)",
            description="Tìm kiếm danh mục cho dropdown form. `kind` nhận 'users' hoặc 'departments'.")
def get_lookup(kind: str, q: str = "", auth: tuple = Depends(deps.current_client)):
    key, client = auth          # (cache key, MsmClient) từ dependency threadpool (ISSUE-010)
    tid = f"{client.username}:lookup"
    try:
        return deps.SVC.lookup(client, tid, kind, q)
    except Exception:
        return []
