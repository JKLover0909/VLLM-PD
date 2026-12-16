"""Pure BM25 retrieval index over tokenized documents."""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Sequence

_TOKEN_RE = re.compile(r"[\wÀ-ỹ]+", re.UNICODE)


def tokenize(text: str, min_length: int = 2) -> list[str]:
    """Lowercase word tokens, dropping tokens shorter than ``min_length``."""
    return [t.lower() for t in _TOKEN_RE.findall(text or "") if len(t) >= min_length]


@dataclass(frozen=True)
class Hit:
    index: int
    score: float
    matched: int
    coverage: float


class BM25Index:
    """Okapi BM25 with the same scoring shape used by the knowledge base."""

    def __init__(self, k1: float = 1.2, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.tf: list[Counter] = []
        self.lengths: list[int] = []
        self.avg_length = 0.0
        self.idf: dict[str, float] = {}
        self.max_idf = 1.0

    def fit(self, documents: Sequence[Sequence[str]]) -> "BM25Index":
        self.tf = [Counter(doc) for doc in documents]
        self.lengths = [sum(c.values()) for c in self.tf]
        df: Counter = Counter()
        for c in self.tf:
            df.update(set(c))
        n = len(self.tf)
        self.avg_length = sum(self.lengths) / max(1, n)
        self.idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}
        self.max_idf = max(self.idf.values()) if self.idf else 1.0
        return self

    def score(self, terms: Sequence[str], limit: int | None = None) -> list[Hit]:
        """Rank indexed documents for ``terms``; best score first, ties by document order."""
        query = list(dict.fromkeys(t for t in terms if t))
        if not query or not self.tf:
            return []
        total_idf = sum(self.idf.get(t, self.max_idf) for t in query)
        if total_idf <= 0:
            return []
        avg = self.avg_length or 1.0
        hits: list[Hit] = []
        for i, counts in enumerate(self.tf):
            matched_tokens = [t for t in query if counts.get(t, 0) > 0]
            if not matched_tokens:
                continue
            matched_idf = sum(self.idf[t] for t in matched_tokens)
            coverage = round(matched_idf / total_idf, 4)
            length_norm = self.k1 * (1 - self.b + self.b * self.lengths[i] / avg)
            score = sum(self.idf[t] * counts[t] * (self.k1 + 1) / (counts[t] + length_norm)
                        for t in matched_tokens)
            if score > 0:
                hits.append(Hit(index=i, score=score, matched=len(matched_tokens), coverage=coverage))
        hits.sort(key=lambda h: (-h.score, h.index))
        return hits[:limit] if limit is not None else hits
