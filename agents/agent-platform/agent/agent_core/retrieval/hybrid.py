"""Hybrid retrieval: Reciprocal Rank Fusion of BM25 and dense vector results."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Callable, Sequence

from .bm25 import BM25Index
from .vector import VectorIndex

_log = logging.getLogger(__name__)


@dataclass(frozen=True)
class HybridHit:
    index: int
    score: float            # fused RRF score
    bm25_score: float = 0.0
    dense_score: float = 0.0
    matched: int = 0
    coverage: float = 0.0
    bm25_rank: int | None = None
    dense_rank: int | None = None


class HybridRetriever:
    """Fuse a BM25 ranking with an optional dense ranking using RRF."""

    def __init__(self, bm25_index: BM25Index, vector_index: VectorIndex | None = None,
                 embed_fn: Callable[[str], list[float] | None] | None = None,
                 k_rrf: int = 60):
        self.bm25_index = bm25_index
        self.vector_index = vector_index
        self.embed_fn = embed_fn
        self.k_rrf = k_rrf

    def search(self, query: str, terms: Sequence[str], limit: int = 5,
               candidate_k: int = 20) -> list[HybridHit]:
        bm25_hits = self.bm25_index.score(terms, limit=candidate_k)
        dense_hits = self._dense_hits(query, candidate_k)

        bm25_ranks = {hit.index: rank for rank, hit in enumerate(bm25_hits, 1)}
        dense_ranks = {hit.index: rank for rank, hit in enumerate(dense_hits, 1)}
        bm25_scores = {hit.index: hit for hit in bm25_hits}
        dense_scores = {hit.index: hit for hit in dense_hits}

        results: list[HybridHit] = []
        for index in bm25_ranks.keys() | dense_ranks.keys():
            bm25_rank = bm25_ranks.get(index)
            dense_rank = dense_ranks.get(index)
            score = 0.0
            if bm25_rank is not None:
                score += 1.0 / (self.k_rrf + bm25_rank)
            if dense_rank is not None:
                score += 1.0 / (self.k_rrf + dense_rank)
            lexical = bm25_scores.get(index)
            semantic = dense_scores.get(index)
            results.append(HybridHit(
                index=index,
                score=score,
                bm25_score=lexical.score if lexical is not None else 0.0,
                dense_score=semantic.score if semantic is not None else 0.0,
                matched=lexical.matched if lexical is not None else 0,
                coverage=lexical.coverage if lexical is not None else 0.0,
                bm25_rank=bm25_rank,
                dense_rank=dense_rank,
            ))

        results.sort(key=lambda hit: (-hit.score, -hit.dense_score, -hit.bm25_score, hit.index))
        return results[:limit]

    def _dense_hits(self, query: str, candidate_k: int):
        """Dense candidates; any embedding failure degrades to BM25 only."""
        if self.vector_index is None or self.embed_fn is None:
            return []
        try:
            query_vector = self.embed_fn(query)
        except Exception as exc:  # noqa: BLE001 - retrieval must never crash the turn
            _log.warning("retrieval.dense_fallback: %s", exc)
            return []
        if not query_vector:
            return []
        return self.vector_index.search(query_vector, limit=candidate_k)
