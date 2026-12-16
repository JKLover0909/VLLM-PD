"""Pure helper for extracting degraded retrieval stats from trace slice."""
from __future__ import annotations

from typing import Sequence


def degraded_retrieval(trace_slice: Sequence[dict]) -> tuple[int, int]:
    """Return (bm25_only_count, total_kb_gates) from trace events slice."""
    bm25_only = 0
    kb_gates = 0
    for e in trace_slice:
        if e.get("event") == "kb.gate":
            kb_gates += 1
            if e.get("mode") == "bm25_only":
                bm25_only += 1
    return bm25_only, kb_gates
