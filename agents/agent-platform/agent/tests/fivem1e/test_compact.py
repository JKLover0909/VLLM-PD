import json

from langgraph.checkpoint.memory import MemorySaver

from domain.fivem1e.compact import MAX_ROWS, compact_tool_message
from domain.fivem1e.reports import summarize
from domain.fivem1e.service import Fivem1eService
from fivem1e_fakes import FakeClient, ScriptedLLM, make_report, tool_call


def _rows(n: int) -> list[dict]:
    return [
        summarize(make_report(f"PCB_5M1E_20260101_{i:04d}", f"HB-C04-2601-{i:02d}", f"Thay đổi {i}"))
        for i in range(n)
    ]


def test_list_is_capped_at_15_rows_and_keeps_totals():
    result = {"total": 40, "returned": 20, "truncated": False, "reports": _rows(20)}

    out = json.loads(compact_tool_message("list_reports", result))

    assert MAX_ROWS == 15
    assert len(out["reports"]) == 15
    assert out["reports_omitted"] == 5
    assert out["total"] == 40 and out["returned"] == 20
    assert out["truncated"] is False
    assert len(result["reports"]) == 20          # input not mutated


def test_rows_keep_only_answer_fields():
    out = json.loads(compact_tool_message("search_reports", {"matched": 1, "returned": 1,
                                                              "truncated": True, "reports": _rows(1)}))
    assert set(out["reports"][0]) == {
        "report_id", "manage_code", "changes", "department_name", "change_type_name",
        "rank", "drbfm", "customer_report", "current_step",
    }
    assert out["truncated"] is True
    assert "reports_omitted" not in out


def test_count_result_is_unchanged():
    result = {"group_by": "rank", "total": 77, "truncated": False,
              "groups": [{"value": "A", "count": 62}, {"value": "B", "count": 15}]}
    assert json.loads(compact_tool_message("count_reports", result)) == result


def test_similar_and_source_are_trimmed():
    similar = [dict(r, score=1.5, matched_terms=["may"]) for r in _rows(3)]
    out = json.loads(compact_tool_message("find_similar_report", {
        "found": True, "source": _rows(1)[0], "similar": similar, "truncated": False, "note": "n"}))
    assert "description" not in out["source"]
    assert out["similar"][0]["score"] == 1.5
    assert out["similar"][0]["matched_terms"] == ["may"]
    assert out["note"] == "n"


def test_detail_error_and_non_dict_pass_through():
    detail = {"found": True, "truncated": False, "report": {"report_id": "X", "progress": {"waiting_steps": ["16"]}}}
    assert json.loads(compact_tool_message("get_report_detail", detail)) == detail
    assert json.loads(compact_tool_message("x", {"error": "boom"})) == {"error": "boom"}
    assert json.loads(compact_tool_message("x", ["a"])) == ["a"]


def test_catalog_lists_capped():
    out = json.loads(compact_tool_message("lookup_department", {
        "count": 52, "departments": [{"code": str(i)} for i in range(52)]}))
    assert len(out["departments"]) == 15
    assert out["departments_omitted"] == 37
    assert out["count"] == 52


def test_llm_tool_call_message_is_compact():
    rows = FakeClient().rows * 5
    llm = ScriptedLLM([
        {"content": "", "tool_calls": [tool_call("list_reports", {"rank": "A"})]},
        {"content": "Có 10 báo cáo hạng A.", "tool_calls": []},
    ])
    svc = Fivem1eService(llm=llm, checkpointer=MemorySaver())

    out = svc.ask(FakeClient(rows=rows), "u:compact-llm", "Cho xem báo cáo")

    sent = json.loads(next(m for m in llm.calls[1]["messages"] if m["role"] == "tool")["content"])
    assert "description" not in sent["reports"][0]
    assert "description" in out["tool_calls"][0]["result"]["reports"][0]
