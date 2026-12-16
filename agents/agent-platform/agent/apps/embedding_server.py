"""Optional local BGE-M3 embedding server (OpenAI-compatible subset).

Run with the dedicated venv, never agent/.venv (torch lives only there):
  scripts/run_embedding.sh   ->   uvicorn embedding_server:app

torch / sentence_transformers are imported lazily inside load_encoder(), so
importing this module (and running the unit tests) never loads torch; the
model is only built when the FastAPI lifespan starts the real server.
"""
import logging
import os
from contextlib import asynccontextmanager
from typing import Callable, Protocol

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel

MODEL_NAME = os.getenv("EMBEDDING_SERVER_MODEL", "BAAI/bge-m3")
SERVED_MODEL = "bge-m3"
MAX_INPUTS = 64

_log = logging.getLogger("embedding_server")


class Encoder(Protocol):
    def encode(self, texts: list[str]) -> list[list[float]]: ...


class _SentenceEncoder:
    """Adapter: L2-normalized fp32 embeddings as plain lists."""

    def __init__(self, model):
        self._model = model

    def encode(self, texts: list[str]) -> list[list[float]]:
        return self._model.encode(texts, normalize_embeddings=True).tolist()


def load_encoder() -> Encoder:
    """Load BGE-M3 (fp32) on CUDA when available. The only place torch is imported."""
    import torch
    from sentence_transformers import SentenceTransformer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(MODEL_NAME, device=device)
    return _SentenceEncoder(model)


class EmbeddingRequest(BaseModel):
    model: str | None = None
    input: str | list[str]


def create_app(encoder_factory: Callable[[], Encoder] = load_encoder) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.encoder = encoder_factory()
        yield

    application = FastAPI(lifespan=lifespan)

    @application.get("/health")
    def health() -> dict:
        return {"status": "ok", "model": SERVED_MODEL}

    @application.post("/v1/embeddings")
    def embeddings(body: EmbeddingRequest, request: Request) -> dict:
        texts = [body.input] if isinstance(body.input, str) else body.input
        if not texts:
            raise HTTPException(status_code=400, detail="input must not be empty")
        if len(texts) > MAX_INPUTS:
            raise HTTPException(status_code=413, detail=f"too many inputs, max {MAX_INPUTS}")
        try:
            vectors = request.app.state.encoder.encode(texts)
        except Exception:
            _log.exception("embedding.encode_failed")
            raise HTTPException(status_code=500, detail="encode failed")
        return {
            "object": "list",
            "model": SERVED_MODEL,
            "data": [
                {"object": "embedding", "index": i, "embedding": v}
                for i, v in enumerate(vectors)
            ],
        }

    return application


app = create_app()
