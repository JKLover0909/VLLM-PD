"""011-T3: hỏi "trang này làm gì" / "tóm tắt trang này" theo màn hình web đang mở.

Frontend gửi `page` (màn hình MSM); backend ground thẳng topic của trang đó thay vì
để BM25 tự đoán (suy đoán thường rơi vào permissions-matrix — đo 08/11), và route
tool tóm tắt sang get_overview / get_machine_detail tuỳ máy đang mở (EGM B8).
"""
import json

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from conftest import MID, _tables
from fakes import FakeClient, FakeLLM, StubKB
from domain.msm import kb
from domain.msm.graph.build import build_graph
from domain.msm.graph.docs import PAGE_HELP_RE, PAGE_TOPICS, doc_grounding
from domain.msm.graph.state import Ctx, load_tb
from domain.msm.tools import Toolbox
from domain.msm.tools.selection import select_tools


def _write(root, rel, meta, body):
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    fm = "\n".join(f"{k}: [{', '.join(v)}]" if isinstance(v, list) else f"{k}: {v}" for k, v in meta.items())
    p.write_text(f"---\n{fm}\n---\n{body}", encoding="utf-8")


def _topic(id_, title, aliases=(), url="/app/x", chat="none", body="## A\n" + "Nội dung mục A. " * 5):
    return f"topics/{id_}.md", {"id": id_, "title": title, "aliases": list(aliases), "url": url, "chat": chat,
                                "tools": [], "sources": ["doc"], "verified_at": "2026-11-08"}, body


def _kb_tb(tmp_path, *topics):
    for t in topics:
        _write(tmp_path, *t)
    return Toolbox(FakeClient(_tables()), kb=kb.KB(tmp_path))


def _hit(chat="read", topic="permissions-matrix"):
    return {"id": topic, "topic": topic, "source": f"topics/{topic}.md", "section": f"{topic} > A",
            "text": "Quyền thao tác nằm ở trang phân quyền.", "chat": chat,
            "url": f"/app/admin/{topic}", "aliases": [], "score": 5.0, "coverage": 1.0, "matched": 4}


# ---------------- kb.topic_chunks

def test_topic_chunks_direct_lookup(tmp_path):
    k = kb.KB(tmp_path / "empty")
    assert k.topic_chunks("machine-list") == []                        # KB rỗng: không lỗi
    for t in (_topic("machine-list", "Danh sách thiết bị đo", chat="write"),
              _topic("permissions-matrix", "Phân quyền")):
        _write(tmp_path, *t)
    _write(tmp_path, "faq/expiring-soon-rule.md",
           {"id": "expiring-soon-rule", "topic": "machine-list", "title": "Sắp đến hạn", "aliases": [],
            "url": "", "chat": "none", "tools": [], "sources": ["doc"], "verified_at": "2026-11-08"},
           "Sắp đến hạn khi còn 45 ngày trở xuống. " * 10)
    k = kb.KB(tmp_path)
    chunks = k.topic_chunks("machine-list", limit=2)
    assert len(chunks) == 2 and all(c["topic"] == "machine-list" for c in chunks)
    assert {c["section"][0] for c in chunks} <= {"D", "H"}             # topic chunks trước, FAQ sau
    assert len(k.topic_chunks("machine-list", limit=1)) == 1           # limit được tôn trọng
    assert k.topic_chunks("khong-ton-tai") == []


# ---------------- doc_grounding theo trang

def test_page_help_grounds_mapped_topic(tmp_path):
    tb = _kb_tb(tmp_path, _topic("machine-list", "Danh sách thiết bị đo", chat="write"),
                _topic("permissions-matrix", "Phân quyền"))
    msgs, rec, grounded = doc_grounding(tb, "trang này làm gì", [], page="msm-machine-list")
    assert grounded is True
    assert rec == {"tool": "search_docs", "args": {"query": "trang này làm gì", "topic": "machine-list"},
                   "error": None, "origin": "docs"}
    assert [c["topic"] for c in json.loads(msgs[1]["content"])["chunks"]] == ["machine-list"]
    assert json.loads(msgs[0]["tool_calls"][0]["function"]["arguments"]) == rec["args"]
    assert msgs[1]["tool_call_id"] == "docs0"


def test_page_help_grounds_with_open_machine(tmp_path):
    tb = _kb_tb(tmp_path, _topic("machine-detail-calibration", "Chi tiết hiệu chuẩn máy", chat="write"))
    # máy đang mở (linked + targets) — luồng thường bị chặn bởi targets, page-help phải vượt qua (EGM B8)
    assert doc_grounding(tb, "trang này làm gì", [MID], targets=[MID]) == ([], None, False)
    msgs, rec, grounded = doc_grounding(tb, "trang này làm gì", [MID], targets=[MID],
                                        page="msm-machine-calibration")
    assert grounded is True
    assert rec["args"]["topic"] == "machine-detail-calibration"
    chunks = json.loads(msgs[1]["content"])["chunks"]
    assert chunks and all(c["topic"] == "machine-detail-calibration" for c in chunks)


def test_page_help_without_page_does_not_ground_permissions():
    assert PAGE_HELP_RE.search("trang này làm gì")                    # regex khớp — chỉ thiếu tín hiệu trang
    msgs, rec, grounded = doc_grounding(Toolbox(FakeClient(_tables()), kb=StubKB([_hit()])),
                                        "trang này làm gì", [], page=None)
    # luồng thường vẫn chạy (BM25 đoán mò) nhưng KHÔNG được coi là grounded
    assert grounded is False
    assert rec is not None and "topic" not in rec["args"]


def test_unknown_page_passthrough():
    stub = StubKB([_hit(chat="none", topic="dashboard")])
    tb = Toolbox(FakeClient(_tables()), kb=stub)
    msgs, rec, grounded = doc_grounding(tb, "trang này làm gì", [], page="totally-new-screen")
    assert stub.queries == ["trang này làm gì"]                       # rơi về luồng tìm kiếm thường, không lỗi
    assert json.loads(msgs[0]["tool_calls"][0]["function"]["arguments"]) == {"query": "trang này làm gì"}
    assert grounded is True                                           # chat none: đúng luật grounding cũ


def test_page_help_unknown_topic_falls_back(tmp_path):
    # trang đã biết nhưng KB chưa có topic tương ứng → luồng thường, không lỗi
    stub = StubKB([_hit()])
    tb = Toolbox(FakeClient(_tables()), kb=stub)
    msgs, rec, grounded = doc_grounding(tb, "trang này làm gì", [], page="msa-plan")
    assert stub.queries == ["trang này làm gì"]
    assert "topic" not in rec["args"] and grounded is False


def test_page_topics_map():
    assert PAGE_TOPICS["msm-machine"] == "machine-list"
    assert PAGE_TOPICS["msm-machine-list"] == "machine-list"
    assert PAGE_TOPICS["msm-machine-calibration"] == "machine-detail-calibration"
    assert PAGE_TOPICS["msm-calib-trace-diagram"] == "trace-diagram-capability"
    assert PAGE_TOPICS["msa-plan"] == "msa-plan-judgement"
    assert PAGE_TOPICS["msa-machine-list"] == "msa-machine"
    assert PAGE_HELP_RE.search("màn hình này có chức năng gì")
    assert PAGE_HELP_RE.search("ở đây hướng dẫn thế nào")
    assert not PAGE_HELP_RE.search("máy AGENT-T01 thế nào")           # không nhắc trang → không khớp


# ---------------- select_tools cho câu tóm tắt

Q_SUM = "tóm tắt trang này"


def test_summary_routing_with_and_without_machine():
    assert "get_machine_detail" in select_tools(Q_SUM, linked=[MID])
    assert "get_machine_detail" in select_tools(Q_SUM, targets=[MID])
    assert "get_overview" in select_tools(Q_SUM, page="msm-machine")
    assert "get_overview" in select_tools(Q_SUM, page="msm-machine-list")


def test_summary_without_machine_no_machine_detail():
    # không có máy đang mở: tóm tắt không được ép gọi get_machine_detail
    # (get_overview luôn nằm trong top BM25 nên không assert được chiều loại trừ của nó)
    for kw in ({"page": None}, {"page": "msa-plan"}, {}):
        tools = select_tools(Q_SUM, **kw)
        assert "get_overview" in tools and "get_machine_detail" not in tools


def test_summary_prefix_needed():
    # không phải câu tóm tắt thì page không ép gọi tool nào thêm (get_overview chỉ đến từ BM25)
    tools = select_tools("trang này làm gì", page="msm-machine")
    assert "get_machine_detail" not in tools


# ---------------- wire qua graph

def _ask(graph, cfg, tb, llm, inp):
    load_tb(tb, graph.get_state(cfg).values)
    tb.llm = llm
    return graph.invoke({"input": inp}, config=cfg, context=Ctx(tb, llm), durability="exit")


def test_graph_page_help_grounds_and_persists_page(tmp_path):
    tb = _kb_tb(tmp_path, _topic("machine-list", "Danh sách thiết bị đo", chat="write"))
    llm = FakeLLM([{"content": "Đây là trang Danh sách thiết bị đo.", "tool_calls": []}])
    graph = build_graph(InMemorySaver())
    cfg = {"configurable": {"thread_id": "t1"}, "recursion_limit": 80}
    st = _ask(graph, cfg, tb, llm, {"type": "ask", "text": "trang này làm gì", "page": "msm-machine-list"})
    docs_calls = [c for c in st["calls"] if c.get("origin") == "docs"]
    assert docs_calls and docs_calls[0]["args"] == {"query": "trang này làm gì", "topic": "machine-list"}
    assert graph.get_state(cfg).values.get("page") == "msm-machine-list"
    assert any("search_docs" in t for t in llm.calls[0]["tools"])     # selected subset vẫn có anchor docs


def test_graph_page_help_with_open_machine(tmp_path):
    tb = _kb_tb(tmp_path, _topic("machine-detail-calibration", "Chi tiết hiệu chuẩn máy", chat="write"))
    llm = FakeLLM([{"content": "Trang này dùng để nhập hiệu chuẩn.", "tool_calls": []}])
    graph = build_graph(InMemorySaver())
    cfg = {"configurable": {"thread_id": "t2"}, "recursion_limit": 80}
    st = _ask(graph, cfg, tb, llm, {"type": "ask", "text": "trang này làm gì",
                                    "page": "msm-machine-calibration", "machine_id": "May11"})
    docs_calls = [c for c in st["calls"] if c.get("origin") == "docs"]
    assert docs_calls and docs_calls[0]["args"]["topic"] == "machine-detail-calibration"
