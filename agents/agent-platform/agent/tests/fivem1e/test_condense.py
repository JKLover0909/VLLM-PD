"""A1b: condense table-heavy answers on turns with a table view (design D4)."""
from langgraph.checkpoint.memory import MemorySaver

from domain.fivem1e import guards, views
from domain.fivem1e.prompts import SYSTEM_PROMPT
from domain.fivem1e.service import Fivem1eService
from fivem1e_fakes import FakeClient, ScriptedLLM, tool_call

# FakeClient REPORTS, list_reports({}) order (checked 2026-11-24): 0119, 0200, 0300, 0400.
FAKE_IDS = ("PCB_5M1E_20251216_0119", "PCB_5M1E_20260106_0200", "PCB_5M1E_20260106_0300", "PCB_5M1E_20260107_0400")
SIX = tuple(f"PCB_5M1E_2026020{i}_000{i}" for i in range(1, 7))     # synthetic ids for the unit-level id rule
VIEW_IDS = frozenset(SIX)
TABLE = "| Mã báo cáo | Hạng |\n|---|---|\n| PCB_5M1E_20251216_0119 | A |"
LIST_CALL = {"content": "", "tool_calls": [tool_call("list_reports", {})]}
QUESTION = "Cho xem báo cáo"          # the code router plans nothing for it (test_s11_empty_answer.py uses it)


def _ga(answer, **kw):
    return guards.guard_action(QUESTION, answer, tools_ran=True, retried=False, **kw)


def _ask(responses, tid, delivered=True, question=QUESTION):
    llm = ScriptedLLM(responses)
    svc = Fivem1eService(llm=llm, checkpointer=MemorySaver())
    return svc, llm, svc.ask(FakeClient(), tid, question, views_delivered=delivered)


def _list_result(tool="list_reports", reports=({"report_id": "X"},)):
    return {"tool": tool, "args": {}, "result": {"total": len(reports), "returned": len(reports),
                                                  "truncated": False, "reports": list(reports)}}


def test_condense_on_markdown_table():
    assert guards.condense_needed(TABLE, frozenset())
    assert guards.condense_needed("A | B\n:--- | ---:\n1 | 2", frozenset())          # no outer pipes
    assert _ga(TABLE, condense_ok=True, view_ids=VIEW_IDS) == "condense"


def test_lone_pipe_row_does_not_trigger():
    assert not guards.condense_needed("Theo hạng:\n| Hạng A | 2 |\n| Hạng B | 2 |", frozenset())   # no separator
    assert not guards.condense_needed("Ngưỡng --- không phải bảng", frozenset())


def test_condense_on_five_view_ids():
    five = "Các báo cáo " + ", ".join(SIX[:5]) + " đều đang chờ."
    assert _ga(five, condense_ok=True, view_ids=VIEW_IDS) == "condense"
    four = "Đáng chú ý " + ", ".join(SIX[:4]) + f"; {SIX[0]} chờ bước 16."            # 5 mentions, 4 distinct
    assert _ga(four, condense_ok=True, view_ids=VIEW_IDS) == "pass"
    outside = ", ".join(f"PCB_5M1E_20990101_000{i}" for i in range(1, 7))
    assert _ga(outside, condense_ok=True, view_ids=VIEW_IDS) == "pass"               # not rows of the view


def test_no_condense_on_short_or_long_prose():
    assert _ga("Có 4 báo cáo, phần lớn hạng A.", condense_ok=True, view_ids=VIEW_IDS) == "pass"
    assert _ga("Nhận xét chung. " * 200, condense_ok=True, view_ids=VIEW_IDS) == "pass"   # length never triggers


def test_no_condense_without_view():
    assert _ga(TABLE) == "pass"                                                       # defaults
    assert _ga(TABLE, condense_ok=False, view_ids=VIEW_IDS) == "pass"
    assert guards.guard_action(QUESTION, TABLE, tools_ran=False, retried=True) != "condense"


def test_blank_answer_still_nudges_first():
    assert _ga("", condense_ok=True, view_ids=VIEW_IDS) == "nudge"
    assert guards.guard_action(QUESTION, " ", tools_ran=True, retried=True,
                               condense_ok=True, view_ids=VIEW_IDS) == "fallback"


def test_condense_source_only_all_view_tools():
    one = _list_result()
    assert views.condense_source([one]) == one["result"]
    assert views.condense_source([_list_result("search_reports")]) is not None
    count = {"tool": "count_reports", "args": {}, "result": {"total": 4, "groups": []}}
    assert views.condense_source([count, one]) is None                               # mixed turn
    assert views.condense_source([one, _list_result("list_reports_by_step")]) is None  # two views: pass
    empty = _list_result(reports=())
    assert views.condense_source([empty]) is None                                    # zero rows: no view
    failed = {"tool": "list_reports", "args": {}, "result": {"error": "BAD_ARGS"}}
    assert views.condense_source([failed, one]) == one["result"]                     # error call: not a view


def test_condense_template_numbers_from_view():
    rows = [{"report_id": f"PCB_5M1E_2026010{i}_0{i}00", "manage_code": f"HB-A0{i}-2601-0{i}",
             "changes": f"Thay đổi {i}"} for i in range(1, 8)]
    text = views.condensed_answer({"total": 37, "returned": 20, "truncated": True, "reports": rows})
    assert text.splitlines() == (
        ["Tìm thấy 37 báo cáo, hiển thị 15 dòng đầu trong bảng bên dưới."]
        + [f"- PCB_5M1E_2026010{i}_0{i}00 (HB-A0{i}-2601-0{i}): Thay đổi {i}" for i in range(1, 6)]
        + [views.TRUNCATED_NOTE])
    search = views.condensed_answer({"matched": 2, "returned": 2, "truncated": False, "reports": rows[:2]})
    assert search.splitlines()[0] == "Tìm thấy 2 báo cáo trong bảng bên dưới."


def test_condense_cells_sanitized():
    row = {"report_id": "PCB_5M1E_20260101_0100", "manage_code": None, "changes": "Đổi | khuôn\n\n  mới"}
    text = views.condensed_answer({"total": 1, "returned": 1, "truncated": False, "reports": [row]})
    assert text.splitlines()[1] == "- PCB_5M1E_20260101_0100 (): Đổi / khuôn mới"


def test_condense_goes_to_answer_not_llm():
    svc, llm, out = _ask([LIST_CALL, {"content": "Có 99 báo cáo:\n" + TABLE, "tool_calls": []}], "u:cond1")
    lines = out["answer"].splitlines()
    assert lines[0] == "Tìm thấy 4 báo cáo trong bảng bên dưới."                       # FakeClient: 4 REPORTS
    assert [line.split(" ")[1] for line in lines[1:]] == list(FAKE_IDS)
    assert "99" not in out["answer"] and "|" not in out["answer"]
    assert len(llm.calls) == 2                                                        # no extra LLM round
    assert out["views"][0]["total"] == 4 and len(out["views"][0]["export_rows"]) == 4  # view untouched
    assert svc._transcript.messages("u:cond1")[-1]["content"] == out["answer"]
    # No state["messages"] assert: answer_node resets messages to [] (graph/nodes.py:343).


def test_no_condense_when_views_not_delivered():
    answer = "Có 4 báo cáo:\n" + TABLE
    _, _, out = _ask([LIST_CALL, {"content": answer, "tool_calls": []}], "u:cond-cl", delivered=False)
    assert out["answer"] == answer and len(out["views"]) == 1
    llm = ScriptedLLM([LIST_CALL, {"content": answer, "tool_calls": []}])
    out = Fivem1eService(llm=llm, checkpointer=MemorySaver()).ask(FakeClient(), "u:cond-def", QUESTION)
    assert out["answer"] == answer                                                    # default is False


def test_mixed_count_and_list_turn_untouched():
    """p1-05 / p1-01 shape: count_reports + list_reports in one turn."""
    both = {"content": "", "tool_calls": [tool_call("count_reports", {"group_by": "rank"}),
                                          tool_call("list_reports", {})]}
    answer = "| Hạng | Số |\n|---|---|\n| A | 2 |\n| B | 2 |"
    _, _, out = _ask([both, {"content": answer, "tool_calls": []}], "u:cond-mix")
    assert out["answer"] == answer and len(out["views"]) == 1


def test_short_answer_untouched():
    _, _, out = _ask([LIST_CALL, {"content": "Có 4 báo cáo, 2 hạng A và 2 hạng B.", "tool_calls": []}], "u:cond2")
    assert out["answer"] == "Có 4 báo cáo, 2 hạng A và 2 hạng B."


def test_no_view_tool_result_untouched():
    answer = "| Bước | Trạng thái |\n|---|---|\n| 16 | Đang chờ |"
    detail = {"content": "", "tool_calls": [tool_call("get_report_detail", {"report_id": FAKE_IDS[0]})]}
    _, _, out = _ask([detail, {"content": answer, "tool_calls": []}], "u:cond3")
    assert out["answer"] == answer and out["views"] == []


def test_followup_ordinal_after_condensed_list():
    llm = ScriptedLLM([
        LIST_CALL,
        {"content": "Danh sách:\n" + TABLE, "tool_calls": []},
        {"content": "", "tool_calls": [tool_call("get_report_detail", {"report_id": FAKE_IDS[2]})]},
        {"content": "Báo cáo đang không chờ bước nào.", "tool_calls": []},
    ])
    svc = Fivem1eService(llm=llm, checkpointer=MemorySaver())
    first = svc.ask(FakeClient(), "u:cond-fu", QUESTION, views_delivered=True)
    assert first["answer"].startswith("Tìm thấy 4 báo cáo")                           # condensed
    svc.ask(FakeClient(), "u:cond-fu", "Cho xem chi tiết cái thứ 3", views_delivered=True)
    assert llm.calls[2]["messages"][-1] == {
        "role": "user",
        "content": f"Cho xem chi tiết cái thứ 3\n[Hệ thống: báo cáo được nhắc tới = {FAKE_IDS[2]}]",
    }


def test_prompt_rule_16():
    assert "16. Khi kết quả có bảng hiển thị" in SYSTEM_PROMPT
    assert "không liệt kê lại quá 5 báo cáo" in SYSTEM_PROMPT
