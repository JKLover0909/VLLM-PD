"""FastAPI server cho ABNORMAL-AGENT tích hợp Web, Chainlit và API v1."""
from __future__ import annotations

import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Literal, Optional

from fastapi import Body, Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse, RedirectResponse, Response
from pydantic import BaseModel, Field

# Thêm agent/ vào sys.path
AGENT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AGENT_ROOT))
APPS_DIR = Path(__file__).resolve().parent
WEB_DIR = AGENT_ROOT / "web" / "abnormal"
PANEL_BASE = AGENT_ROOT / "web" / "_shared" / "agent-panel-base.js"

os.environ.setdefault("CHAINLIT_APP_ROOT", str(APPS_DIR))

from domain.abnormal import config
from domain.abnormal.client import AbnormalApiError, AbnormalAuthError, AbnormalClient
from domain.abnormal.insight import build_digest, render_markdown, render_html
from domain.abnormal.domain import make_direct_url
from domain.abnormal.service import ThreadBusy
from agent_core.llm import LLMBusy
from agent_core.session import make_thread_id
import deps
import api_v1
from apps._shared.panel_bundle import read_panel_bundle

_FORM_ID_RE = re.compile(r"Q0202-(?:06|07)-\d{8}-\d{4}")
_SESSION_ID_FIELD = Field(default=None, max_length=64, pattern=r"\A[A-Za-z0-9_-]*\z")
VERSION = "0.3-" + time.strftime("%Y%m%d%H%M")

app = FastAPI(title="Abnormal Agent API", version="0.1")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(AbnormalAuthError)
async def _auth_error(_req, exc: AbnormalAuthError):
    """JWT giả / hết hạn ở bất kỳ đâu → 401 để panel yêu cầu đăng nhập lại."""
    return JSONResponse({"detail": str(exc)}, status_code=401)


class LoginIn(BaseModel):
    username: str
    password: str


def _web_tid(client, session_id: Optional[str]) -> str:
    try:
        return make_thread_id(getattr(client, "username", "viewer"), "web", session_id)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


class ChatIn(BaseModel):
    message: str
    form_id: Optional[str] = None
    category: Optional[str] = "Q0202-06"
    page: Optional[str] = None
    machine_id: Optional[str] = None
    via: Optional[str] = None
    session_id: Optional[str] = _SESSION_ID_FIELD


class ChatOut(BaseModel):
    answer: str
    direct_url: Optional[str] = None
    tool_calls: list[dict[str, Any]] = []
    steps: list[str] = []
    pills: list[str] = []
    nav: Optional[dict[str, Any]] = None
    message_id: Optional[str] = None


class ConfirmIn(BaseModel):
    action_id: str
    session_id: Optional[str] = _SESSION_ID_FIELD


class FeedbackIn(BaseModel):
    message_id: str
    score: Literal[1, -1]
    comment: Optional[str] = None
    session_id: Optional[str] = _SESSION_ID_FIELD


class StopIn(BaseModel):
    session_id: Optional[str] = _SESSION_ID_FIELD


class ResetIn(BaseModel):
    session_id: Optional[str] = _SESSION_ID_FIELD


@app.get("/agent/health")
def health():
    return {
        "ok": True,
        "service": "abnormal-agent",
        "version": VERSION,
        "engine": deps.SVC.engine,
        "mes_api": config.MES_API_URL,
        "llm_base": config.LLM_BASE_URL,
    }


@app.post("/agent/login")
def login(body: LoginIn):
    """Đăng nhập bằng tài khoản MES để lấy JWT token."""
    client = AbnormalClient(username=body.username, password=body.password)
    try:
        data = client.signin()
    except AbnormalApiError as e:
        raise HTTPException(status_code=401, detail=str(e)) from e
    return {
        "token": client.token,
        "user": data.get("user") if isinstance(data, dict) else {"username": body.username},
    }


@app.post("/agent/chat", response_model=ChatOut)
def chat(body: ChatIn, auth: tuple = Depends(deps.current_client)):
    """API chat chính cho Web widget và hệ thống bên ngoài."""
    key, client = auth
    tid = _web_tid(client, body.session_id)

    try:
        res = deps.SVC.ask(
            client=client,
            thread_id=tid,
            message=body.message,
            form_id=body.form_id,
            category=body.category or "Q0202-06",
            page=body.page,
            machine_id=body.machine_id,
        )
    except AbnormalAuthError as e:
        deps.CLIENTS.pop(key, None)
        raise HTTPException(status_code=401, detail="Phiên đăng nhập hết hạn") from e
    except LLMBusy as e:
        raise HTTPException(status_code=503, detail="LLM_BUSY") from e
    except ThreadBusy as e:
        raise HTTPException(status_code=409, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Lỗi xử lý agent: {str(e)}") from e

    answer = res.get("answer") or ""
    direct_url = res.get("direct_url")
    if not direct_url:
        matches = _FORM_ID_RE.findall(answer)
        if matches:
            direct_url = make_direct_url(matches[0])
        elif body.form_id:
            direct_url = make_direct_url(body.form_id)

    return ChatOut(
        answer=answer,
        direct_url=direct_url,
        tool_calls=res.get("tool_calls") or [],
        steps=res.get("steps") or [],
        pills=res.get("pills") or [],
        nav=res.get("nav"),
        message_id=res.get("message_id"),
    )


@app.post("/agent/feedback")
def feedback(body: FeedbackIn, auth: tuple = Depends(deps.current_client)):
    """Góp ý cho một câu trả lời; thread lấy server-side đúng như /agent/chat."""
    _, client = auth
    username = getattr(client, "username", "viewer")
    tid = _web_tid(client, body.session_id)
    deps.SVC.feedback(username, tid, body.message_id, body.score, body.comment)
    return {"ok": True}


@app.post("/agent/stop")
def stop_chat(body: StopIn | None = Body(default=None),
              auth: tuple = Depends(deps.current_client)):
    _, client = auth
    tid = _web_tid(client, body.session_id if body else None)
    deps.SVC.stop(tid)
    return {"ok": True}


@app.post("/agent/upload")
async def upload(file: UploadFile = File(...), session_id: Optional[str] = Form(default=None),
                 auth: tuple = Depends(deps.current_client)):
    key, client = auth
    tid = _web_tid(client, session_id)      # 422 trước khi đọc/upload file
    if not deps.valid_upload_type(file.filename, file.content_type):
        raise HTTPException(415, "Chỉ nhận PDF / PNG / JPG / WEBP")
    data = await file.read(deps.MAX_UPLOAD + 1)
    if len(data) > deps.MAX_UPLOAD:
        raise HTTPException(413, "File quá 20MB")
    try:
        url = client.upload(file.filename or "file", data, file.content_type or "application/octet-stream")
        out = deps.SVC.add_upload(client, tid, file.filename or "file", url, data, file.content_type)
    except AbnormalAuthError:
        deps.CLIENTS.pop(key, None)
        raise
    except AbnormalApiError as e:
        raise HTTPException(502, str(e)) from e
    return out


@app.post("/agent/confirm")
def confirm(body: ConfirmIn, auth: tuple = Depends(deps.current_client)):
    key, client = auth
    tid = _web_tid(client, body.session_id)
    try:
        out = deps.SVC.confirm(client, tid, body.action_id)
    except AbnormalAuthError:
        deps.CLIENTS.pop(key, None)
        raise
    if out is None:
        raise HTTPException(404, "Thao tác không tồn tại hoặc đã hết hạn")
    return out


@app.post("/agent/cancel")
def cancel(body: ConfirmIn, auth: tuple = Depends(deps.current_client)):
    key, client = auth
    tid = _web_tid(client, body.session_id)
    try:
        ok = deps.SVC.cancel(client, tid, body.action_id)
    except AbnormalAuthError:
        deps.CLIENTS.pop(key, None)
        raise
    if not ok:
        raise HTTPException(404, "Thao tác không tồn tại hoặc đã hết hạn")
    return {"ok": True}


@app.post("/agent/reset")
def reset_conversation(body: ResetIn | None = Body(default=None),
                       auth: tuple = Depends(deps.current_client)):
    """Xóa trạng thái hội thoại trên server cho widget."""
    _, client = auth
    tid = _web_tid(client, body.session_id if body else None)
    try:
        deps.SVC.reset(tid)
    except ThreadBusy as exc:
        raise HTTPException(status_code=409, detail="Hội thoại đang bận xử lý.") from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Không đặt lại được hội thoại.") from exc
    return {"ok": True}


@app.get("/agent/digest")
def get_digest(format: str = "json", auth: tuple = Depends(deps.current_client)):
    """Bản tin tổng hợp tình hình sự cố bất thường."""
    _, client = auth
    try:
        d = build_digest(client)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Lỗi tạo bản tin: {e}") from e

    fmt = (format or "json").lower()
    if fmt == "md":
        return PlainTextResponse(render_markdown(d), media_type="text/markdown; charset=utf-8")
    if fmt == "html":
        return HTMLResponse(render_html(d))
    return JSONResponse(d)


@app.get("/agent/panel.js")
def panel_js():
    """Base dùng chung + panel Abnormal, ghép thành một file để host vẫn nhúng 1 thẻ script."""
    panel_file = WEB_DIR / "abnormal-agent-panel.js"
    if not PANEL_BASE.exists() or not panel_file.exists():
        raise HTTPException(status_code=404, detail="File panel.js không tồn tại")
    return Response(content=read_panel_bundle(PANEL_BASE, panel_file),
                    media_type="application/javascript")


@app.get("/demo")
def demo_page():
    """Trang demo mô phỏng nhúng widget."""
    demo_file = WEB_DIR / "abnormal-demo.html"
    if not demo_file.exists():
        raise HTTPException(status_code=404, detail="File abnormal-demo.html không tồn tại")
    return FileResponse(demo_file, media_type="text/html")


@app.get("/")
def root():
    return RedirectResponse(url="/chat")


# Mount API v1 router
app.include_router(api_v1.router)

# Mount Chainlit UI tại /chat
try:
    from chainlit.utils import mount_chainlit
    mount_chainlit(app=app, target=str(APPS_DIR / "chainlit_app.py"), path="/chat")
except Exception as e:
    print(f"Warning: Không thể mount Chainlit UI: {e}")
