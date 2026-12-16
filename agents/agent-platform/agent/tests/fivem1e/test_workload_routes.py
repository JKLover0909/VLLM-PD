"""B4: waiting workload questions route to one count_reports call; counts are code-built."""
import pytest
from domain.fivem1e.intents import plan_tool_calls
from domain.fivem1e.tools.lookup import WAITING_NOTE, count_reports
from fivem1e_fakes import FakeClient

@pytest.mark.parametrize("question, args", [
    ("Bước nào đang có nhiều báo cáo chờ nhất?", {"group_by": "waiting_step", "waiting": True}),
    ("Bộ phận nào có nhiều báo cáo đang chờ nhất?", {"group_by": "department", "waiting": True}),
    ("Bước 16 đang chờ ở những bộ phận nào?", {"group_by": "department", "waiting_step": "16"}),
    ("Bước 7 chờ ở bộ phận nào", {"group_by": "department", "waiting_step": "07"}),
])
def test_route_workload(question, args):
    assert plan_tool_calls(question, []) == [{"tool": "count_reports", "args": args}]

@pytest.mark.parametrize("question", ["Bước 35 đang chờ ở những bộ phận nào?",
                                      "Bước 16 đang chờ ở những bộ phận nào tháng 11?"])
def test_route_workload_refuses(question):
    assert plan_tool_calls(question, []) == []

def test_cho_meaning_for_is_not_waiting():
    assert plan_tool_calls("Bộ phận nào có nhiều báo cáo cho khách hàng nhất", []) != [
        {"tool": "count_reports", "args": {"group_by": "department", "waiting": True}}]

def test_step_department_counts_and_note():
    out = count_reports(FakeClient(), "department", waiting_step="16")
    assert out["total"] == 1 and out["groups"] == [{"value": "Ép / Pressing", "count": 1}]
    assert out["note"] == WAITING_NOTE

def test_waiting_step_counts_status_one_only():
    out = count_reports(FakeClient(), "waiting_step", waiting=True)
    assert out["total"] == 3
    assert out["groups"] == [{"value": "12", "count": 1}, {"value": "16", "count": 1}, {"value": "20", "count": 1}]
