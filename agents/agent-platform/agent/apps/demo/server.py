"""FastAPI tối giản cho domain demo.

    agent/.venv/bin/python -m uvicorn server:app --app-dir agent/apps/demo --port 8702
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # agent/

from domain.demo.bundle import bundle  # noqa: E402

app = FastAPI(title="Demo Agent API", version="0.1")
_service = bundle.service_factory()


class ChatIn(BaseModel):
    message: str
    thread_id: str = "default"


@app.post("/agent/chat")
@app.post("/chat")
def chat(body: ChatIn) -> dict:
    return _service.ask(body.thread_id, body.message)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "domain": bundle.domain_id}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("DEMO_PORT", "8702")))
