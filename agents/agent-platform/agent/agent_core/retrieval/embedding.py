"""OpenAI-compatible embedding client (vLLM / llama.cpp / TEI `/v1/embeddings`)."""
from __future__ import annotations

import threading
import time
from typing import Any, Callable, Protocol, Sequence

import requests

from .. import config
from ..audit.trace import log

BATCH_SIZE = 64
QUERY_MAX_CHARS = 2000


class EmbeddingProviderError(RuntimeError):
    """HTTP 4xx or malformed body."""


class EmbeddingUnavailableError(EmbeddingProviderError):
    """Service unavailable: connect error, timeout, HTTP >= 500 or cooling down."""


class EmbeddingProvider(Protocol):
    model: str

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class OpenAIEmbeddingClient:
    """Thin client over an OpenAI-compatible embeddings endpoint."""

    def __init__(self, base_url: str | None = None, model: str | None = None,
                 api_key: str | None = None, timeout: float | None = None,
                 query_timeout: float | None = None, cooldown_s: float | None = None,
                 clock: Callable[[], float] = time.monotonic):
        self.base_url = (base_url or config.EMBEDDING_BASE_URL).rstrip("/")
        self.model = model or config.EMBEDDING_MODEL
        self.timeout = config.EMBEDDING_INIT_TIMEOUT_S if timeout is None else timeout
        self.query_timeout = (config.EMBEDDING_QUERY_TIMEOUT_S if query_timeout is None
                              else query_timeout)
        self.cooldown_s = config.EMBEDDING_COOLDOWN_S if cooldown_s is None else cooldown_s
        self.clock = clock
        self._down_until: float = 0.0
        self._lock = threading.Lock()
        self.s = requests.Session()
        key = config.EMBEDDING_API_KEY if api_key is None else api_key
        if key:
            self.s.headers["Authorization"] = f"Bearer {key}"

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed every text (batched); empty input makes no request."""
        if not texts:
            return []
        vectors: list[list[float]] = []
        for start in range(0, len(texts), BATCH_SIZE):
            vectors.extend(self._post(list(texts[start:start + BATCH_SIZE]), self.timeout))
        return vectors

    def embed_query(self, text: str) -> list[float]:
        """Embed one query with the short query timeout, honoring the cooldown."""
        with self._lock:
            if self.clock() < self._down_until:
                raise EmbeddingUnavailableError("embedding cooling down")
        try:
            return self._post([text[:QUERY_MAX_CHARS]], self.query_timeout)[0]
        except EmbeddingUnavailableError as exc:
            with self._lock:
                self._down_until = self.clock() + self.cooldown_s
            log("embedding.cooldown_start",
                error=str(exc)[:200],
                cooldown_s=self.cooldown_s,
                query_timeout_s=self.query_timeout)
            raise

    def _post(self, batch: list[str], timeout: float) -> list[list[float]]:
        try:
            r = self.s.post(f"{self.base_url}/embeddings",
                            json={"model": self.model, "input": batch}, timeout=timeout)
        except requests.RequestException as exc:
            raise EmbeddingUnavailableError(f"embedding request failed: {exc}") from exc
        if r.status_code >= 500:
            raise EmbeddingUnavailableError(f"embedding HTTP {r.status_code}")
        if r.status_code >= 400:
            raise EmbeddingProviderError(f"embedding HTTP {r.status_code}")
        try:
            data: Any = sorted(r.json()["data"], key=lambda d: d["index"])
            vectors = [[float(x) for x in d["embedding"]] for d in data]
        except (ValueError, KeyError, TypeError) as exc:
            raise EmbeddingProviderError("malformed embedding response") from exc
        if len(vectors) != len(batch):
            raise EmbeddingProviderError(f"expected {len(batch)} vectors, got {len(vectors)}")
        return vectors


def from_config() -> OpenAIEmbeddingClient | None:
    """Production client, or ``None`` when embeddings are switched off."""
    return OpenAIEmbeddingClient() if config.EMBEDDING_ENABLED else None
