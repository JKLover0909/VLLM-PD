"""In-memory dense vector index using L2-normalized cosine similarity."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence


def _normalize(vector: Sequence[float]) -> list[float]:
    """Scale ``vector`` to unit L2 length; a zero vector stays zero."""
    norm = math.sqrt(sum(x * x for x in vector))
    if norm == 0.0:
        return [0.0] * len(vector)
    return [x / norm for x in vector]


@dataclass(frozen=True)
class VectorHit:
    index: int
    score: float


class VectorIndex:
    """Cosine-similarity index; vectors are normalized once at add time."""

    def __init__(self) -> None:
        self._items: list[tuple[int, list[float]]] = []
        self._next_index = 0

    def fit(self, vectors: Sequence[Sequence[float]]) -> "VectorIndex":
        self._items = []
        self._next_index = 0
        for vector in vectors:
            self.add(vector)
        return self

    def add(self, vector: Sequence[float], index: int | None = None) -> None:
        position = self._next_index if index is None else index
        self._items.append((position, _normalize(vector)))
        self._next_index = max(self._next_index, position + 1)

    def search(self, query_vector: Sequence[float], limit: int | None = None,
               min_score: float = -1.0) -> list[VectorHit]:
        if not self._items:
            return []
        query = _normalize(query_vector)
        if not any(query):
            return []
        hits = [VectorHit(index=index, score=sum(a * b for a, b in zip(query, vector)))
                for index, vector in self._items]
        hits = [hit for hit in hits if hit.score >= min_score]
        hits.sort(key=lambda hit: (-hit.score, hit.index))
        return hits[:limit] if limit is not None else hits
