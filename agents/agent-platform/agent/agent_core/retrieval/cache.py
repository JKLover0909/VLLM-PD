"""Persistent embedding cache keyed by sha256(model:text); atomic writes."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
from pathlib import Path
from typing import Mapping, Sequence

CACHE_VERSION = 1


class EmbeddingCache:
    """Content-addressed vector store; a cache problem never breaks the caller."""

    def __init__(self, cache_file: Path):
        self.cache_file = Path(cache_file)
        self.entries: dict[str, list[float]] = {}
        self.dirty = False
        self.load()

    @staticmethod
    def cache_key(model: str, text: str) -> str:
        return hashlib.sha256(f"{model}:{text}".encode("utf-8")).hexdigest()

    def load(self) -> None:
        """(Re)read the cache file; any problem starts from an empty cache."""
        self.entries = {}
        self.dirty = False
        if not self.cache_file.exists():
            return
        try:
            data = json.loads(self.cache_file.read_text(encoding="utf-8"))
            if (not isinstance(data, dict) or data.get("version") != CACHE_VERSION
                    or not isinstance(data.get("entries"), dict)):
                raise ValueError("unsupported cache shape")
            self.entries = {str(k): [float(x) for x in v] for k, v in data["entries"].items()}
        except (OSError, ValueError, TypeError) as exc:
            self.entries = {}
            logging.getLogger(__name__).warning("embedding_cache.unreadable: %s (%s)",
                                                self.cache_file, exc)

    def get(self, model: str, text: str) -> list[float] | None:
        vector = self.entries.get(self.cache_key(model, text))
        return None if vector is None else list(vector)

    def set_many(self, model: str, items: Mapping[str, Sequence[float]]) -> None:
        if not items:
            return
        for text, vector in items.items():
            self.entries[self.cache_key(model, text)] = [float(x) for x in vector]
        self.dirty = True

    def save(self) -> None:
        """Write atomically through a temp file; dirty only clears after success."""
        if not self.dirty:
            return
        parent = self.cache_file.parent
        parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=parent, prefix=self.cache_file.name + ".", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump({"version": CACHE_VERSION, "entries": self.entries}, f,
                          separators=(",", ":"))
            os.replace(tmp, self.cache_file)
        except BaseException:
            try:
                os.remove(tmp)
            except FileNotFoundError:
                pass
            raise
        self.dirty = False
