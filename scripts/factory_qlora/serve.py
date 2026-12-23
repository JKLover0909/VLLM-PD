"""Offline, single-GPU inference for the optional Meibook Dev router."""
import os
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from .cases import ROUTE
from .evaluate import validated_decision
from .local import generate, load_model


class RouteRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str = Field(min_length=1, max_length=512)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = load_model(
        Path(os.environ["FACTORY_MODEL_DIR"]), Path(os.environ["FACTORY_ADAPTER_DIR"]),
    )
    # Pay the CUDA initialization cost before reporting readiness.
    predict("Tra tồn kho WMS cho vật tư DEMO-731?")
    yield
    del app.state.model


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
_gpu = Lock()


def predict(question: str) -> dict:
    messages = [{"role": "system", "content": ROUTE}, {"role": "user", "content": question}]
    answer = generate(*app.state.model, [messages], 48)[0]
    return validated_decision(question, answer)


@app.get("/health")
def health():
    return {"status": "ok", "adapter": "router-v2"}


@app.post("/route")
def route(body: RouteRequest):
    if not _gpu.acquire(blocking=False):
        raise HTTPException(503, "Router busy")
    try:
        return predict(body.question)
    finally:
        _gpu.release()
