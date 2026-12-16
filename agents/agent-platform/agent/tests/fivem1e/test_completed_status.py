"""C14: Done/Handling tab counts via the existing ``waiting`` filter (web rule, E3/R5).

The web decides Handling from ``Process[].Status === "1"``; no ``Completed_Status`` boolean
and no ``completed`` parameter anywhere (design rev 2 §6 C14).
"""
import inspect

from domain.fivem1e import client, intents, reports
from domain.fivem1e.intents import plan_tool_calls
from domain.fivem1e.tools import TOOLS
from domain.fivem1e.tools.lookup import count_reports
from fivem1e_fakes import REPORTS, FakeClient


def test_handling_question_uses_waiting_true():
    assert plan_tool_calls("Có bao nhiêu báo cáo đang xử lý?", []) == [
        {"tool": "count_reports", "args": {"waiting": True}}
    ]


def test_done_question_uses_waiting_false():
    assert plan_tool_calls("Có bao nhiêu báo cáo đã xong?", []) == [
        {"tool": "count_reports", "args": {"waiting": False}}
    ]


def test_completed_tab_counts_match_waiting_filter():
    handling = [r for r in REPORTS if reports.progress(r)["current_step"] is not None]
    assert len(handling) == 3
    out_handling = count_reports(FakeClient(), "rank", waiting=True)
    assert out_handling["total"] == 3
    out_done = count_reports(FakeClient(), "rank", waiting=False)
    assert out_done["total"] == 1


def test_no_completed_param_or_completed_status_used():
    assert "completed" not in TOOLS["count_reports"]["parameters"]["properties"]
    assert not hasattr(reports, "completed_flag")
    source = inspect.getsource(reports)
    assert "Completed_Status" not in source
    # Design rev2 §7: the web rule is Process[].Status only; no Completed_Status anywhere.
    assert "Completed_Status" not in inspect.getsource(client)
    assert "Completed_Status" not in inspect.getsource(intents)
