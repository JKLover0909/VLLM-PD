"""C12: guide KB (knowledge/fivem1e), search_guide tool, prompt rules 4/6/7/13/15 (rev 2)."""
import re
from pathlib import Path

from domain.fivem1e import config
from domain.fivem1e.guards import nudge_text
from domain.fivem1e.kb_guide import GuideKB
from domain.fivem1e.prompts import SYSTEM_PROMPT
from domain.fivem1e.tools import TOOLS, get_llm_tools_schema
from domain.fivem1e.tools.guide import search_guide


def test_search_guide_send_email_gate():
    out = search_guide("làm sao gửi báo cáo cho trưởng bộ phận", kb=GuideKB(), limit=5)
    assert out["source"] == "guide"
    assert out["hits"]
    text = " ".join(hit["text"] for hit in out["hits"])
    assert "Lưu và gửi email" in text
    assert "không sửa được" in text
    assert "trưởng bộ phận" in text


def test_search_guide_delete_only_before_head():
    out = search_guide("xoá báo cáo được không", kb=GuideKB())
    assert out["source"] == "guide"
    assert out["hits"]
    text = " ".join(hit["text"] for hit in out["hits"])
    assert "xóa báo cáo" in text.lower() or "Xóa báo cáo" in text
    assert "chưa thực hiện" in text


def test_search_guide_no_hit_returns_chua_co_thong_tin():
    out = search_guide("món ăn Hà Nội", kb=GuideKB())
    assert out["hits"] == []
    assert out["note"] == "Chưa có thông tin"


def test_search_guide_without_kb_returns_note():
    assert search_guide("gửi báo cáo") == {
        "hits": [], "source": "guide", "note": "Chưa có thông tin",
    }


def test_search_guide_schema_hides_kb_and_has_query_limit():
    props = TOOLS["search_guide"]["parameters"]["properties"]
    assert set(props) == {"query", "limit"}
    assert TOOLS["search_guide"]["parameters"]["required"] == ["query"]


def test_guide_kb_files_exist_and_cite_guide_pages():
    files = sorted(Path(config.KB_DIR).glob("*.md"))
    assert {p.name for p in files} >= {
        "01_quy_trinh_bao_cao.md", "02_thiet_lap_email.md", "03_sua_xoa_bao_cao.md",
    }
    for path in files:
        text = path.read_text(encoding="utf-8")
        assert re.search(r"mục 4\.\d.*trang \d+", text, re.S), path.name


def test_guide_kb_has_no_email_or_phone():
    email_rx = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+")
    phone_rx = re.compile(r"\b(?:\+84|0)\d{8,10}\b")
    for path in Path(config.KB_DIR).glob("*.md"):
        text = path.read_text(encoding="utf-8")
        assert not email_rx.search(text), path.name
        assert not phone_rx.search(text), path.name


def test_prompt_rules_4_6_7_13_15_consistent():
    # Rule 4: the web table has no step names, but a tool may return one.
    assert "Chưa có thông tin về tên bước" in SYSTEM_PROMPT
    assert "nếu một tool trả về tên bước" in SYSTEM_PROMPT.lower()
    # Rule 6: the agent may describe the guide workflow but never performs it.
    assert "không thực hiện" in SYSTEM_PROMPT
    assert "search_guide" in SYSTEM_PROMPT
    # Rule 13: the guide exists; answers cite it.
    assert "theo tài liệu hướng dẫn" in SYSTEM_PROMPT
    assert "Chưa có tài liệu hướng dẫn" not in SYSTEM_PROMPT
    assert "chưa có tài liệu hướng dẫn" not in SYSTEM_PROMPT
    # Rules 7/15: "no timestamps / cannot detect stuck" scoped to the web tools.
    assert "không có thời điểm từng bước" in SYSTEM_PROMPT
    assert "tool web" in SYSTEM_PROMPT
    assert "không gọi các báo cáo đó là bị kẹt" in SYSTEM_PROMPT


def test_search_guide_in_schema_and_nudge_list():
    names = {item["function"]["name"] for item in get_llm_tools_schema()}
    assert "search_guide" in names
    assert "search_guide" in nudge_text()


def test_graph_executes_search_guide_with_kb_injected():
    from langgraph.checkpoint.memory import MemorySaver

    from fivem1e_fakes import FakeClient, ScriptedLLM, tool_call

    from domain.fivem1e.service import Fivem1eService

    def _say(text: str) -> dict:
        return {"content": text, "tool_calls": []}

    llm = ScriptedLLM([
        {"content": "", "tool_calls": [tool_call("search_guide", {"query": "xoá báo cáo được không"})]},
        _say("Theo tài liệu hướng dẫn: chỉ xóa được khi chưa gửi lên trưởng bộ phận."),
    ])
    svc = Fivem1eService(llm=llm, checkpointer=MemorySaver())
    out = svc.ask(FakeClient(), "u:guide", "xoá báo cáo được không")
    assert [c["tool"] for c in out["tool_calls"]] == ["search_guide"]
    tool_msg = next(
        m for m in llm.calls[1]["messages"]
        if m.get("role") == "tool" and m.get("name") == "search_guide"
    )
    assert "chưa thực hiện" in tool_msg["content"]  # real hit, not the empty-KB note
