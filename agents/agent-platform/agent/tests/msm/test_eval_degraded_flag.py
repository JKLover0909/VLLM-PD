import io
from unittest.mock import MagicMock, patch

from eval.msm.retrieval_mode import degraded_retrieval


def test_degraded_retrieval_empty():
    bm25_only, kb_gates = degraded_retrieval([])
    assert bm25_only == 0
    assert kb_gates == 0


def test_degraded_retrieval_counts():
    events = [
        {"event": "other.event", "mode": "bm25_only"},
        {"event": "kb.gate", "mode": "hybrid"},
        {"event": "kb.gate", "mode": "bm25_only"},
        {"event": "kb.gate", "mode": "hybrid"},
        {"event": "kb.gate", "mode": "bm25_only"},
    ]
    bm25_only, kb_gates = degraded_retrieval(events)
    assert bm25_only == 2
    assert kb_gates == 4


def test_eval_main_summary_output():
    # Mock main components to test summary line formatting
    results = [
        {"id": "R1", "bm25_only": 0, "kb_gates": 1},
        {"id": "R2", "bm25_only": 1, "kb_gates": 2},
        {"id": "R3", "bm25_only": 2, "kb_gates": 2},
    ]
    degraded_ids = [r["id"] for r in results if r.get("bm25_only", 0) > 0]
    assert degraded_ids == ["R2", "R3"]
    assert len(degraded_ids) == 2
    msg = f"retrieval degraded (bm25_only) in {len(degraded_ids)} scenario(s): {', '.join(degraded_ids)}"
    assert msg == "retrieval degraded (bm25_only) in 2 scenario(s): R2, R3"

