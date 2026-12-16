import json

from conftest import _tables
from fakes import FakeClient, StubKB
from domain.msm import kb, trace
from domain.msm.graph.docs import doc_grounding
from domain.msm.prompts import SYSTEM
from domain.msm.tools import Toolbox, registry


def h(topic="trace-diagram-capability", m=3, c=1.0, d=0.0, mode="hybrid", chat="none"):
    return {"id": topic, "topic": topic, "source": f"topics/{topic}.md", "section": f"{topic} > A",
            "text": "Vào menu Sơ đồ dẫn chuẩn, bấm Thêm.", "chat": chat,
            "url": "/app/msm-machine/msm-calib-trace-diagram", "aliases": [], "score": 0.03,
            "coverage": c, "matched": m, "dense_score": d, "bm25_score": 1.0, "retrieval_mode": mode}


KHO_DAU = [h("machine-archive", 1, 0.644, 0.373), h("dashboard", 1, 0.356, 0.307),
           h("navigation-overview", 1, 0.356, 0.33)]              # live, "kho dầu ở đâu"


def test_constants():
    assert (kb.DENSE_CONFIDENT_THRESHOLD, kb.DENSE_MULTI_FLOOR, kb.GROUNDING_DENSE_THRESHOLD) == (0.52, 0.47, 0.72)
    assert (kb.COVERAGE_MIN, kb.COVERAGE_MIN_MULTI) == (0.70, 0.30)


def test_accented():
    assert kb.accented("kho dầu ở đâu") is True
    assert kb.accented("them nang luc hieu chinh") is False
    assert kb.accented("add calibration capability") is False
    assert kb.accented("") is False


def test_relevant_arms():
    assert kb.relevant(h(m=2, c=0.70, d=0.0), "kho dầu") is True                 # strong lexical
    assert kb.relevant(h(m=5, c=0.26, d=0.545), "kế hoạch tháng 11") is True    # dense arm (R5)
    assert kb.relevant(h(m=3, c=0.306, d=0.472), "sửa PIC của máy đo") is True  # multi arm, above floor
    assert all(not kb.relevant(x, "kho dầu ở đâu") for x in KHO_DAU)


def test_relevant_floor_only_for_accented_hybrid():
    ood = h("permissions-matrix", m=3, c=0.404, d=0.463)                       # live, "đổi ca làm việc..."
    assert kb.relevant(ood, "đổi ca làm việc với đồng nghiệp") is False
    assert kb.relevant(ood, "doi ca lam viec voi dong nghiep") is True          # unaccented: pre-007 rule
    assert kb.relevant({**ood, "retrieval_mode": "bm25_only"}, "đổi ca làm việc với đồng nghiệp") is True
    assert kb.relevant(ood) is True                                              # no query = unaccented


def test_confident_explicit_threshold_keeps_pre007_rule():
    assert kb.confident([h(m=0, c=0.0, d=0.72)], threshold=kb.COVERAGE_MIN) is True
    assert kb.confident([h(m=0, c=0.0, d=0.60)], threshold=kb.COVERAGE_MIN) is False
    assert kb.confident([h(m=3, c=0.36, d=0.45)], threshold=kb.COVERAGE_MIN) is True
    assert kb.confident([h(m=3, c=0.36, d=0.45)], query="Phán định máy là Đạt") is False


def test_log_gate_fields():
    n = len(trace.TRACE)
    row = kb.log_gate("L2", [h(d=0.61), h(d=0.4)], 1, 1, "drop_tail", "kho dầu")
    assert trace.TRACE[n:] == [row]
    assert {k: row[k] for k in ("event", "layer", "query", "accented", "mode", "top1_dense", "top2_dense", "gap",
                                "top1_matched", "top1_coverage", "kept", "delivered", "decision")} == \
        {"event": "kb.gate", "layer": "L2", "query": "kho dầu", "accented": True, "mode": "hybrid",
         "top1_dense": 0.61, "top2_dense": 0.4, "gap": 0.21, "top1_matched": 3, "top1_coverage": 1.0,
         "kept": 1, "delivered": 1, "decision": "drop_tail"}
    assert kb.log_gate("L2", [], 0, 0, "abstain")["mode"] == "none"


NO_DOCS = {"found": False, "chunks": [], "message": "Tài liệu hệ thống MSM không có thông tin về nội dung này."}


def _call(hits, q):
    n = len(trace.TRACE)
    out = Toolbox(FakeClient(_tables()), kb=StubKB(hits)).call("search_docs", {"query": q})
    return out, [e for e in trace.TRACE[n:] if e["event"] == "kb.gate"]


def test_search_docs_abstains_exactly():
    out, ev = _call(KHO_DAU, "kho dầu ở đâu")
    assert out == NO_DOCS
    assert [(e["layer"], e["decision"], e["kept"], e["delivered"]) for e in ev] == [("L2", "abstain", 0, 0)]
    assert ev[0]["query"] == "kho dầu ở đâu" and ev[0]["accented"] is True


def test_search_docs_empty_hits_abstains_and_logs():
    out, ev = _call([], "??")
    assert out == NO_DOCS and ev[0]["mode"] == "none" and ev[0]["top1_dense"] == 0.0


def test_search_docs_drops_tail():
    out, ev = _call([h(), h("dashboard", m=1, c=0.3, d=0.2)], "thêm năng lực hiệu chuẩn")
    assert out["found"] is True and [c["topic"] for c in out["chunks"]] == ["trace-diagram-capability"]
    assert "message" not in out
    assert (ev[0]["decision"], ev[0]["kept"], ev[0]["delivered"]) == ("drop_tail", 1, 1)


def test_search_docs_keeps_all():
    out, ev = _call([h(), h("calibration-plan", m=5, c=0.26, d=0.545)], "thêm năng lực hiệu chuẩn")
    assert len(out["chunks"]) == 2 and ev[0]["decision"] == "keep"


def test_search_docs_floor_uses_query():
    ood = [h("permissions-matrix", m=3, c=0.404, d=0.463)]
    assert _call(ood, "đổi ca làm việc với đồng nghiệp")[0] == NO_DOCS
    assert _call(ood, "doi ca lam viec voi dong nghiep")[0]["found"] is True


def test_search_docs_description_forbids_data():
    d = registry.REGISTRY["search_docs"].description
    assert "KHÔNG dùng để lấy số liệu thiết bị (số lượng, ngày hạn, danh sách máy)" in d


def test_prompt_rule3_found_false():
    assert "Khi search_docs trả found=false" in SYSTEM
    assert "KHÔNG nêu tên menu, màn hình hay đường dẫn MSM nào" in SYSTEM
    assert "quy tắc này ưu tiên hơn mục 6" in SYSTEM
    assert "KHÔNG gọi search_docs để lấy số liệu thiết bị" in SYSTEM
    assert "search_docs trả found=false thì theo mục 3" in SYSTEM


Q = "thêm năng lực hiệu chuẩn"


def _ground(hits, q=Q, linked=()):
    n = len(trace.TRACE)
    r = doc_grounding(Toolbox(FakeClient(_tables()), kb=StubKB(hits)), q, list(linked))
    return r, [e for e in trace.TRACE[n:] if e["event"] == "kb.gate"]


def test_l1_drops_weak_tail_and_logs_ground():
    (msgs, rec, _), ev = _ground([h(), h("dashboard", m=1, c=0.3, d=0.2)])
    assert [c["topic"] for c in json.loads(msgs[1]["content"])["chunks"]] == ["trace-diagram-capability"]
    assert [(e["layer"], e["decision"], e["kept"], e["delivered"]) for e in ev] == [("L1", "ground", 1, 1)]


def test_l1_skip_is_logged():
    r, ev = _ground(KHO_DAU, "kho dầu ở đâu")
    assert r == ([], None, False) and [(e["layer"], e["decision"]) for e in ev] == [("L1", "skip")]


def test_l1_keeps_pre007_rule():
    assert _ground([h(m=3, c=0.36, d=0.45, mode="bm25_only")])[0][0] != []          # multi arm, BM25 mode: no floor
    assert _ground([h(m=0, c=0.0, d=0.60)])[0] == ([], None, False)  # dense below 0.72


def test_l1_requires_relevant_top1():
    ood = [h("permissions-matrix", m=3, c=0.404, d=0.463)]                     # live, "đổi ca làm việc..."
    r, ev = _ground(ood, "đổi ca làm việc với đồng nghiệp")
    assert r == ([], None, False) and [(e["layer"], e["decision"]) for e in ev] == [("L1", "skip")]
    assert _ground(ood, "doi ca lam viec voi dong nghiep")[0][0] != []        # unaccented: pre-007 rule
    assert _ground([h(m=3, c=0.36, d=0.45)])[0] == ([], None, False)           # accented hybrid below floor


