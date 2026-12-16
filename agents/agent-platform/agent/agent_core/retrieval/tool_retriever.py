"""Generic ToolRetriever for dynamic schema selection."""
from __future__ import annotations

import unicodedata
from typing import Callable, Sequence

from .bm25 import BM25Index, tokenize
from .hybrid import HybridRetriever
from .vector import VectorIndex


def _fold(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text)
    return "".join(c for c in nfkd if not unicodedata.combining(c))


class ToolRetriever:
    """Retrieves tool names matching a natural language query."""

    def __init__(self, specs: Sequence[dict], embed_fn: Callable[[str], list[float] | None] | None = None):
        self.specs = list(specs)
        self.names = [s["function"]["name"] for s in self.specs]
        self.name_to_idx = {name: i for i, name in enumerate(self.names)}
        self.embed_fn = embed_fn

        # Build corpus with snake_case replacement and parameter descriptions (EGM F-01)
        docs: list[list[str]] = []
        for s in self.specs:
            fn = s.get("function") or {}
            raw_name = fn.get("name") or ""
            spaced_name = raw_name.replace("_", " ")
            desc = fn.get("description") or ""
            params = (fn.get("parameters") or {}).get("properties", {})
            param_parts = []
            for p_name, p_spec in params.items():
                p_desc = p_spec.get("description", "") if isinstance(p_spec, dict) else ""
                param_parts.append(f"{p_name.replace('_', ' ')} {p_desc}")
            props_text = " ".join(param_parts)
            full_text = f"{raw_name} {spaced_name} {desc} {props_text}"
            normalized = _fold(unicodedata.normalize("NFC", full_text))
            docs.append(tokenize(normalized))

        self.bm25 = BM25Index().fit(docs)
        self.vector_index: VectorIndex | None = None
        self.hybrid = HybridRetriever(self.bm25, self.vector_index, self.embed_fn)

    def retrieve(self, query: str, limit: int = 4, candidates: Sequence[str] | None = None) -> list[str]:
        if not self.specs:
            return []
        candidate_indices = None
        if candidates is not None:
            candidate_indices = {self.name_to_idx[c] for c in candidates if c in self.name_to_idx}
            if not candidate_indices:
                return []

        norm_query = _fold(unicodedata.normalize("NFC", query))
        terms = tokenize(norm_query)
        hits = self.hybrid.search(query, terms, limit=len(self.specs))

        results: list[str] = []
        for hit in hits:
            if candidate_indices is not None and hit.index not in candidate_indices:
                continue
            results.append(self.names[hit.index])
            if len(results) >= limit:
                break
        return results
