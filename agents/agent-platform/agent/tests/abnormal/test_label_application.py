"""Labels in every output path and real SSE progress labels (design G3/D8, task A3)."""
import datetime as dt

import pytest
from langgraph.checkpoint.memory import MemorySaver

from domain.abnormal.graph.build import build_graph
from domain.abnormal.graph.nodes import _format_step
from domain.abnormal.graph.state import Ctx
from domain.abnormal.insight.digest import build_digest, render_markdown
from domain.abnormal.kb import KB
from domain.abnormal.service import AbnormalService
from domain.abnormal.tools.lookup import get_report_detail
from domain.abnormal.tools.reasoning import find_similar_cases

FID = "Q0202-06-20261128-0001"


def _days_ago(days: int) -> str:
    return (dt.datetime.now() - dt.timedelta(days=days)).strftime("%Y-%m-%d %H:%M:%S")


class FakeClient:
    def __init__(self, rows=None):
        self.rows = rows or []

    def list_reports(self, abnormal="AB_PRODUCT_MKHC", condition=None, limit=16, offset=0):
        return list(self.rows)

    def count_reports(self, abnormal="AB_PRODUCT_MKHC", condition=None):
        return len(self.rows)

    def get_form(self, form_id, category="Q0202-06", user_id=None):
        return {"Form_Id": form_id, "form_data": {}, "Cell_Id_Grant_List": []}

    def get_product_reports(self, limit=50, **kw):
        return list(self.rows)

    def get_machine_reports(self, limit=50, **kw):
        return []


class _DoneLLM:
    def chat(self, messages, tools=None):
        return {"content": "Đã xử lý xong.", "tool_calls": []}


def test_get_report_detail_carries_vietnamese_labels():
    client = FakeClient([{"Form_Id": FID, "Step_Name": "Register", "Status": "3",
                          "Progress": "100%", "Full_Name": "Nguyen Van A"}])
    out = get_report_detail(client, FID)
    assert out["step_name"] == "Khai báo"
    assert out["status"] == "Hoàn thành"


def test_find_similar_cases_carries_vietnamese_labels():
    client = FakeClient([{"Form_Id": FID, "Abnormal_Level": "C1", "Step_Name": "Approve",
                          "Status": "2", "Progress": "100%"}])
    case = find_similar_cases(client)["cases"][0]
    assert case["abnormal_level"] == "C-1"
    assert case["step_name"] == "Nghiệm thu"
    assert case["status"] == "Đang xử lý (giai đoạn cuối)"


def test_digest_labels_machine_level_and_step():
    row = {"Form_Id": FID, "Progress": "10%", "Abnormal_Level": "C1",
           "Step_Name": "Register", "Full_Name": "A", "Create_Date": _days_ago(6)}
    digest = build_digest(FakeClient([row]))
    counts = digest["level_counts"]
    assert "C-1" in counts and "C-2" in counts
    assert counts["C-1"] == 1
    assert "C1" not in counts
    assert digest["stuck_items"][0]["level"] == "C-1"
    assert digest["stuck_items"][0]["step_name"] == "Khai báo"
    assert "Cấp C-1" in render_markdown(digest)
    assert "Bước: Khai báo" in render_markdown(digest)


def test_format_step_has_statistics_branch():
    by_product = _format_step({"tool": "get_statistics", "args": {"scope": "product", "window": "1m"}})
    by_machine = _format_step({"tool": "get_statistics", "args": {"scope": "machine", "window": "all"}})
    assert "sản phẩm" in by_product
    assert "1 tháng" in by_product
    assert "thiết bị" in by_machine
    assert "tất cả" in by_machine


def test_tool_events_carry_vietnamese_label():
    graph = build_graph(client=FakeClient(), kb=KB(), llm=_DoneLLM(), checkpointer=MemorySaver())
    events = list(graph.stream(
        {"messages": [{"role": "user", "content": "xem báo cáo bất kỳ"}]},
        config={"configurable": {"thread_id": "u:a3-tools"}},
        context=Ctx(message_id="m1"),
        stream_mode="custom",
    ))
    starts = [e for e in events if e.get("type") == "tool_start"]
    ends = [e for e in events if e.get("type") == "tool_end"]
    assert starts and ends
    assert all(e.get("label") for e in starts)
    assert all(e.get("label") for e in ends)
    assert "báo cáo" in starts[0]["label"]


@pytest.mark.parametrize("message,expected", [
    ("thống kê báo cáo theo sản phẩm", "Thống kê"),
    ("xem báo cáo bất kỳ", "Tìm kiếm"),
])
def test_plan_event_carries_derived_label(tmp_path, message, expected):
    svc = AbnormalService(db_path=tmp_path / "plan.sqlite", kb=KB(), llm=_DoneLLM())
    events = list(svc.ask_stream(FakeClient(), "u:a3-plan", message))
    plans = [e for e in events if e.get("type") == "plan"]
    assert plans
    assert expected in plans[0]["label"]
