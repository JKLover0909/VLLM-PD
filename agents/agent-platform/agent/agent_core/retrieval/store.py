"""In-memory document collection backed by a BM25 index."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

from .bm25 import BM25Index, tokenize


@dataclass
class Document:
    id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


class DocumentStore:
    """Collect documents and search them; the tokenizer is injectable (e.g. accent folding)."""

    def __init__(self, tokenizer: Callable[[str], Sequence[str]] = tokenize):
        self._tokenizer = tokenizer
        self.documents: list[Document] = []
        self.index = BM25Index()

    def add(self, document: Document) -> None:
        self.documents.append(document)
        self._reindex()

    def extend(self, documents: Sequence[Document]) -> None:
        self.documents.extend(documents)
        self._reindex()

    def _reindex(self) -> None:
        self.index.fit([self._tokenizer(d.text) for d in self.documents])

    def search(self, query: str, k: int = 5) -> list[dict]:
        hits = self.index.score(self._tokenizer(query), limit=k)
        out: list[dict] = []
        for hit in hits:
            doc = self.documents[hit.index]
            out.append({"id": doc.id, "text": doc.text, "metadata": doc.metadata,
                        "score": hit.score, "matched": hit.matched, "coverage": hit.coverage})
        return out
