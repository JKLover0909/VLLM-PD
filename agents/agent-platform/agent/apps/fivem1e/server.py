"""FastAPI app for the 5M1E Agent: health endpoint plus the Chainlit chat page.

    agent/.venv/bin/python -m uvicorn server:app --app-dir agent/apps/fivem1e --port 8703
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import RedirectResponse

AGENT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AGENT_ROOT))
APPS_DIR = Path(__file__).resolve().parent

os.environ.setdefault("CHAINLIT_APP_ROOT", str(APPS_DIR))

from domain.fivem1e import config  # noqa: E402
from domain.fivem1e.client import Fivem1eApiError, Fivem1eAuthError, Fivem1eClient  # noqa: E402

VERSION = "0.1-" + time.strftime("%Y%m%d%H%M")

app = FastAPI(title="5M1E Agent API", version="0.1")

try:
    from .api_v1 import LoginIn, router as api_v1_router  # noqa: E402
except ImportError:
    from api_v1 import LoginIn, router as api_v1_router  # noqa: E402
app.include_router(api_v1_router)


@app.post("/agent/login", summary="Đăng nhập 5M1E lấy JWT")
def login(body: LoginIn) -> dict:
    c = Fivem1eClient(body.username, body.password)
    try:
        token = c.signin()
    except (Fivem1eAuthError, Fivem1eApiError) as exc:
        raise HTTPException(401, f"Đăng nhập 5M1E thất bại: {exc}") from exc
    return {"token": token, "user": {"username": c.username}}


@app.get("/agent/health")
@app.get("/health")
def health() -> dict:
    return {
        "ok": True,
        "service": "fivem1e-agent",
        "domain": "fivem1e",
        "version": VERSION,
        "engine": "graph",
        "api_url": config.API_URL,
        "llm_base": config.LLM_BASE_URL,
    }


@app.get("/")
def root():
    return RedirectResponse(url="/chat")


try:
    from chainlit.utils import mount_chainlit

    mount_chainlit(app=app, target=str(APPS_DIR / "chainlit_app.py"), path="/chat")
except Exception as exc:  # noqa: BLE001
    print(f"Warning: Không thể mount Chainlit UI: {exc}")
