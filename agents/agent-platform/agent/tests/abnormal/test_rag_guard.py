"""Unit tests cho Guarded Hybrid RAG & Anti-Hallucination Retrieval (Feature 007)."""
from __future__ import annotations

from domain.abnormal.kb import (
    KB,
    relevant,
    confident,
    accented,
    DENSE_CONFIDENT_THRESHOLD,
    DENSE_MULTI_FLOOR,
    COVERAGE_MIN,
    COVERAGE_MIN_MULTI,
)
from domain.abnormal.tools.kb_tool import search_knowledge, NO_DOCS_MESSAGE


def test_relevant_and_confident_logic():
    # 1. Lexical arm (m >= 2, c >= COVERAGE_MIN)
    hit_high_cov = {"matched": 2, "coverage": 0.75, "dense_score": 0.40}
    assert relevant(hit_high_cov, "quy trình bước 1") is True
    assert confident([hit_high_cov], query="quy trình bước 1") is True

    # 2. Dense arm (dense >= DENSE_CONFIDENT_THRESHOLD)
    hit_high_dense = {"matched": 1, "coverage": 0.20, "dense_score": DENSE_CONFIDENT_THRESHOLD + 0.05}
    assert relevant(hit_high_dense, "câu hỏi ngữ nghĩa") is True

    # 3. Hybrid floor: câu có dấu, dense < DENSE_MULTI_FLOOR (0.47) -> BỊ CHẶN (Anti-Hallucination)
    ood_hybrid = {"matched": 3, "coverage": 0.35, "dense_score": 0.42, "retrieval_mode": "hybrid"}
    assert relevant(ood_hybrid, "đổi ca làm việc với đồng nghiệp") is False

    # 4. Out-of-Domain hoàn toàn
    hit_ood = {"matched": 0, "coverage": 0.0, "dense_score": 0.15}
    assert relevant(hit_ood, "thời tiết ngày mai") is False
    assert confident([hit_ood], query="thời tiết ngày mai") is False


def test_accented():
    assert accented("kho dầu ở đâu") is True
    assert accented("quy trinh 7 buoc") is False
    assert accented("process flow") is False


def test_search_knowledge_in_domain():
    kb = KB()
    res = search_knowledge(kb, query="quy trình 7 bước xử lý bất thường")
    assert res["found"] is True
    assert len(res["results"]) > 0
    assert any("7 bước" in r["section"].lower() or "quy trình" in r["section"].lower() for r in res["results"])


def test_search_knowledge_out_of_domain():
    kb = KB()
    # Các câu hỏi ngoài phạm vi tài liệu nghiệp vụ
    for q in ["kho dầu ở đâu", "cách nấu lẩu thái", "cách nấu canh chua"]:
        res = search_knowledge(kb, query=q)
        assert res["found"] is False, f"Failed on {q}: {res}"
        assert res["message"] == NO_DOCS_MESSAGE
