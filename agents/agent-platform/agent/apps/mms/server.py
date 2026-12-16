"""FastAPI app for the MMS read-only agent (REST + Chainlit, no auth).

    agent/.venv/bin/python -m uvicorn server:app --app-dir agent/apps/mms --port 8704
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

AGENT_ROOT = Path(__file__).resolve().parents[2]  # agent/
APPS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(AGENT_ROOT))
sys.path.insert(0, str(APPS_DIR))

os.environ.setdefault("CHAINLIT_APP_ROOT", str(APPS_DIR))

import deps  # noqa: E402
from domain.mms.service import ThreadBusy  # noqa: E402

app = FastAPI(title="MMS Agent API", version="0.1")

try:
    from .api_v1 import router as api_v1_router  # noqa: E402
except ImportError:
    from api_v1 import router as api_v1_router  # noqa: E402
app.include_router(api_v1_router)


class ChatIn(BaseModel):
    message: str
    thread_id: str = "default"
    ui_language: str | None = None
    language: str | None = None


@app.post("/agent/chat")
def chat(body: ChatIn) -> dict:
    effective = body.ui_language or body.language
    try:
        if effective is not None:
            return deps.get_service().ask(
                body.thread_id, body.message, ui_language=effective
            )
        return deps.get_service().ask(body.thread_id, body.message)
    except ThreadBusy as exc:
        raise HTTPException(status_code=409, detail="thread busy") from exc


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "domain": "mms",
        "data_configured": bool(os.getenv("MMS_VIEW_API_URL")),
    }


# Mount Chainlit UI tại /chat
try:
    from chainlit.utils import mount_chainlit

    mount_chainlit(app=app, target=str(APPS_DIR / "chainlit_app.py"), path="/chat")
except Exception as e:  # noqa: BLE001
    print(f"Warning: Không thể mount Chainlit UI: {e}")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("AGENT_PORT", "8704")))
