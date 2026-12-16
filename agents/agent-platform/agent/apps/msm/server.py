"""MSM Agent API — cầu nối giữa website MSM (panel chat) và Agent.

    agent/.venv/bin/python -m uvicorn server:app --app-dir agent/apps/msm --port 8700

Xác thực: panel gửi JWT của chính người dùng (cookie `token` của web MSM) trong header Authorization.
Agent gọi MSM bằng token đó → danh tính & audit đúng người; quyền ghi kiểm thêm bằng MSM_USER_PERMISSION.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Literal

import unicodedata

from fastapi import Body, Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse, RedirectResponse, Response
from pydantic import BaseModel, Field, field_validator

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # agent/
APPS = Path(__file__).resolve().parent
os.environ.setdefault("CHAINLIT_APP_ROOT", str(APPS))          # Chainlit đọc config/.files ở đây

from domain.msm import config, trace  # noqa: E402
from domain.msm.client import MsmApiError, MsmAuthError, MsmClient  # noqa: E402
from domain.msm.insight import digest  # noqa: E402

# config.load_env(agent/.env) đã chạy ở import trên → CHAINLIT_AUTH_SECRET có trong os.environ.
import form_props  # noqa: E402
from domain.msm import forms  # noqa: E402
from domain.msm.service import ThreadBusy  # noqa: E402
from agent_core.session import make_thread_id  # noqa: E402
from chainlit.utils import mount_chainlit  # noqa: E402

import deps  # noqa: E402 — tham chiếu deps.SVC/deps.client_for_token lúc gọi để test monkeypatch được
import api_v1  # noqa: E402
import service_api  # noqa: E402
from apps._shared.panel_bundle import read_panel_bundle  # noqa: E402

trace.set_sink(config.LOG_DIR / "server_trace.jsonl")
app = FastAPI(title="MSM Agent API", version="0.1")
_cors_origins = [config.WEB_URL, f"http://localhost:{config.PORT}", f"http://127.0.0.1:{config.PORT}"]
_cors_origins += [o.strip() for o in os.getenv("AGENT_CORS_ORIGINS", "").split(",") if o.strip()]
app.add_middleware(CORSMiddleware, allow_origins=list(dict.fromkeys(_cors_origins)),
                   allow_methods=["*"], allow_headers=["*"])
VERSION = "0.3-" + time.strftime("%Y%m%d%H%M")      # thời điểm process nạp code (phát hiện lệch bản, B9)


@app.exception_handler(MsmAuthError)
async def _auth_error(_req, exc: MsmAuthError):
    """JWT giả / hết hạn ở bất kỳ đâu → 401 để panel yêu cầu đăng nhập lại (B1, B7 doc 13)."""
    return JSONResponse({"detail": str(exc)}, status_code=401)


WEB = Path(__file__).resolve().parents[2] / "web" / "msm"
PANEL_BASE = Path(__file__).resolve().parents[2] / "web" / "_shared" / "agent-panel-base.js"


def _validate_screen_field(v: str | None) -> str | None:
    if v is None:
        return None
    if len(v) > 120:
        raise ValueError("Tối đa 120 ký tự")
    if any(c in "[]\r\n  " or ord(c) < 32 or ord(c) == 127 or unicodedata.category(c).startswith("C")
           for c in v):
        raise ValueError("Không được chứa ký tự điều khiển, dấu xuống dòng hoặc ngoặc vuông")
    return v


SESSION_ID_FIELD = Field(default=None, max_length=64, pattern=r"\A[A-Za-z0-9_-]*\z")


def _panel_tid(client, session_id: str | None) -> str:
    try:
        return make_thread_id(client.username, "panel", session_id)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


class ChatIn(BaseModel):
    message: str
    page: str | None = None          # vd "msm-machine-list"
    machine_id: str | None = None    # máy đang mở trên màn hình (nếu có)
    via: str | None = None           # nguồn gửi: "pill" (bấm nút gợi ý) hay None (gõ tay)
    session_id: str | None = SESSION_ID_FIELD

    @field_validator("page", "machine_id")
    @classmethod
    def _check_screen_fields(cls, v: str | None) -> str | None:
        return _validate_screen_field(v)


class FormSubmitIn(BaseModel):
    kind: str
    values: dict = {}
    action_id: str | None = None
    session_id: str | None = SESSION_ID_FIELD


class LookupIn(BaseModel):
    kind: str
    q: str = ""
    session_id: str | None = SESSION_ID_FIELD


class ConfirmIn(BaseModel):
    action_id: str
    session_id: str | None = SESSION_ID_FIELD


class FeedbackIn(BaseModel):
    message_id: str
    score: Literal[1, -1]
    comment: str | None = None
    session_id: str | None = SESSION_ID_FIELD


class ResetIn(BaseModel):
    session_id: str | None = SESSION_ID_FIELD


class LoginIn(BaseModel):
    username: str
    password: str


@app.get("/agent/health")
def health():
    return {"ok": True, "version": VERSION, "engine": deps.SVC.engine}   # không lộ model/số phiên (B6)


@app.post("/agent/login")
def login(body: LoginIn):
    """Chỉ dùng cho trang demo độc lập (ngoài web MSM). Trong web MSM panel dùng cookie token sẵn có."""
    c = MsmClient(body.username, body.password)
    try:
        user = c.signin()
    except MsmApiError as e:
        raise HTTPException(401, str(e)) from e
    return {"token": c.token, "user": user}


@app.post("/agent/chat")
def chat(body: ChatIn, auth: tuple = Depends(deps.current_client)):
    key, client = auth          # (cache key, MsmClient) từ dependency threadpool (ISSUE-010)
    tid = _panel_tid(client, body.session_id)
    if body.via == "pill":
        trace.log("chat.pill", user=client.username, page=body.page)
    try:
        out = deps.SVC.ask(client, tid, body.message, body.page, body.machine_id)
    except MsmAuthError:
        deps.CLIENTS.pop(key, None)
        raise
    except MsmApiError as e:
        raise HTTPException(502, f"Lỗi gọi hệ thống MSM: {e}") from e
    return {
        "answer": out["answer"],
        "pending": out["pending"],
        "tool_calls": out["tool_calls"],
        "forms": [form_props.build(f) for f in out.get("forms") or []],
        "nav": out.get("nav"),
        "ui_action": out.get("ui_action"),
        "pills": out.get("pills") or [],
        "steps": out.get("steps") or [],
        "message_id": out.get("message_id") or "",
    }


@app.post("/agent/feedback")
def feedback(body: FeedbackIn, auth: tuple = Depends(deps.current_client)):
    """Góp ý cho một câu trả lời; thread lấy server-side đúng như /agent/chat."""
    _, client = auth
    tid = _panel_tid(client, body.session_id)
    try:
        deps.SVC.feedback(client.username, tid, body.message_id, body.score, body.comment)
    except KeyError:
        raise HTTPException(404, "Câu trả lời không tồn tại.")
    return {"ok": True}


@app.post("/agent/form")
def submit_form(body: FormSubmitIn, auth: tuple = Depends(deps.current_client)):
    """WebICT submit form điền thông tin máy hoặc hiệu chuẩn/phán định."""
    key, client = auth          # (cache key, MsmClient) từ dependency threadpool (ISSUE-010)
    tid = _panel_tid(client, body.session_id)
    if not body.action_id and body.kind not in forms.FORM_KINDS:
        raise HTTPException(422, "Loại form không hợp lệ.")
    try:
        if body.action_id:
            res = deps.SVC.revise(client, tid, body.action_id, body.values)
        else:
            res = deps.SVC.propose(client, tid, body.kind, body.values)
    except ThreadBusy:
        raise HTTPException(409, "Hội thoại đang bận xử lý.")
    except MsmAuthError:
        deps.CLIENTS.pop(key, None)
        raise
    except KeyError:
        raise HTTPException(404, "Thẻ thao tác không tồn tại.")
    except ValueError as exc:
        raise HTTPException(422, str(exc))
    except MsmApiError as e:
        raise HTTPException(502, f"Lỗi gọi hệ thống MSM: {e}") from e
    if "errors" in res:
        raise HTTPException(422, detail={"message": "Dữ liệu không hợp lệ", "errors": res["errors"]})
    if "error" in res:
        code = res["error"]
        if code == "BAD_ARGS":
            raise HTTPException(422, detail={"message": res.get("message") or "Tham số không hợp lệ.", "errors": {"_form": res.get("message")}})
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


@app.post("/agent/lookup")
def lookup(body: LookupIn, auth: tuple = Depends(deps.current_client)):
    """Gợi ý danh mục (users, departments) cho dropdown của WebICT."""
    key, client = auth          # (cache key, MsmClient) từ dependency threadpool (ISSUE-010)
    tid = _panel_tid(client, body.session_id)
    try:
        return deps.SVC.lookup(client, tid, body.kind, body.q)
    except MsmAuthError:
        deps.CLIENTS.pop(key, None)
        raise
    except Exception:
        return []


@app.post("/agent/upload")
async def upload(file: UploadFile = File(...), session_id: str | None = Form(default=None),
                 auth: tuple = Depends(deps.current_client)):
    """Panel gửi file (kéo-thả) → Agent upload lên file-common bằng JWT người dùng → ghi nhận cho thao tác kế tiếp."""
    key, client = auth          # (cache key, MsmClient) từ dependency threadpool (ISSUE-010)
    tid = _panel_tid(client, session_id)       # 422 trước khi đọc/upload file
    if not deps.valid_upload_type(file.filename, file.content_type):
        raise HTTPException(415, "Chỉ nhận PDF / PNG / JPG / WEBP (chứng chỉ, biên bản)")   # B3
    data = await file.read(deps.MAX_UPLOAD + 1)                 # đọc tối đa giới hạn + 1 byte, không đọc hết file lớn
    if len(data) > deps.MAX_UPLOAD:
        raise HTTPException(413, "File quá 20MB")
    try:
        url = client.upload(file.filename or "file", data, file.content_type or "application/octet-stream")
        out = deps.SVC.add_upload(client, tid, file.filename or "file",
                             url, data, file.content_type)
    except MsmAuthError:
        deps.CLIENTS.pop(key, None)
        raise
    except MsmApiError as e:
        raise HTTPException(502, str(e)) from e
    return {k: v for k, v in out.items()}


@app.post("/agent/confirm")
def confirm(body: ConfirmIn, auth: tuple = Depends(deps.current_client)):
    key, client = auth          # (cache key, MsmClient) từ dependency threadpool (ISSUE-010)
    tid = _panel_tid(client, body.session_id)
    try:
        out = deps.SVC.confirm(client, tid, body.action_id)
    except MsmAuthError:
        deps.CLIENTS.pop(key, None)
        raise
    if out is None:
        raise HTTPException(404, "Thao tác không tồn tại hoặc đã hết hạn")
    resp = {"answer": out["answer"], "result": out["result"]}
    if out["result"].get("pending"):
        resp["pending"] = [out["result"]["pending"]]
    return resp


@app.post("/agent/cancel")
def cancel(body: ConfirmIn, auth: tuple = Depends(deps.current_client)):
    key, client = auth          # (cache key, MsmClient) từ dependency threadpool (ISSUE-010)
    tid = _panel_tid(client, body.session_id)
    try:
        ok = deps.SVC.cancel(client, tid, body.action_id)   # B8
    except MsmAuthError:
        deps.CLIENTS.pop(key, None)
        raise
    if not ok:
        raise HTTPException(404, "Thao tác không tồn tại hoặc đã hết hạn")
    return {"ok": True}


@app.post("/agent/reset")
def reset_conversation(body: ResetIn | None = Body(default=None),
                       auth: tuple = Depends(deps.current_client)):
    """Xóa lịch sử hội thoại trên server cho panel."""
    key, client = auth          # (cache key, MsmClient) từ dependency threadpool (ISSUE-010)
    tid = _panel_tid(client, body.session_id if body else None)
    try:
        deps.SVC.reset(tid)
    except ThreadBusy as exc:
        raise HTTPException(409, "Hội thoại đang bận xử lý.") from exc
    except Exception as exc:
        trace.log("reset.error", thread_id=tid, error=repr(exc)[:200])
        raise HTTPException(500, "Không đặt lại được hội thoại.") from exc
    return {"ok": True}


@app.get("/agent/digest")
def agent_digest(pic: str | None = None, format: str = "json", auth: tuple = Depends(deps.current_client)):
    """Bản tin buổi sáng (chỉ đọc). `pic` bỏ trống = tài khoản hiện tại; admin = toàn bộ."""
    key, client = auth          # (cache key, MsmClient) từ dependency threadpool (ISSUE-010)
    try:
        d = digest.build_digest(client, pic or None)
    except MsmAuthError:
        deps.CLIENTS.pop(key, None)
        raise
    fmt = (format or "json").lower()
    if fmt == "md":
        return PlainTextResponse(digest.render_markdown(d), media_type="text/markdown; charset=utf-8")
    if fmt == "html":
        return HTMLResponse(digest.render_html(d))
    if fmt != "json":
        raise HTTPException(400, "format phải là json, md hoặc html")
    return JSONResponse(d)


@app.get("/agent/panel.js")
def panel_js():
    """Base dùng chung + panel MSM, ghép thành một file để host vẫn nhúng 1 thẻ script."""
    panel_file = WEB / "msm-agent-panel.js"
    if not PANEL_BASE.exists() or not panel_file.exists():
        raise HTTPException(status_code=404, detail="File panel.js không tồn tại")
    return Response(content=read_panel_bundle(PANEL_BASE, panel_file),
                    media_type="application/javascript")


@app.get("/")
def root():
    return RedirectResponse("/chat")


@app.get("/legacy")
def demo():
    return FileResponse(WEB / "demo.html")


app.include_router(api_v1.router)
app.include_router(service_api.router)
app.include_router(service_api.metrics_router)


# Chainlit đọc CHAINLIT_APP_ROOT (đặt ở đầu file) cho .chainlit/, chainlit.md, .files/.
mount_chainlit(app=app, target=str(APPS / "chainlit_app.py"), path="/chat")
