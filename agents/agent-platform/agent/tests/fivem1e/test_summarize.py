"""B1: summarize_report tool and its narrow routes."""
import pytest
from domain.fivem1e import reports
from domain.fivem1e.intents import plan_tool_calls
from domain.fivem1e.tools.lookup import SUMMARY_LIMIT_NOTE, summarize_report
from fivem1e_fakes import REPORTS, FakeClient

ID = "PCB_5M1E_20251216_0119"

def test_summary_facts_from_progress():
    facts = reports.summary_facts(REPORTS[0])
    assert facts["report_id"] == ID and facts["current_step"] == "16"
    assert facts["done_count"] == 15 and facts["done_steps"][0] == "01"
    assert facts["not_reached_steps"] == [f"{i:02d}" for i in range(17, 31)]
    assert facts["done_count"] == 15 and facts["skipped_count"] == 0
    assert facts["not_reached_count"] == 14
    assert facts["dates"] == [{"label": "Ngày phát hành", "value": "2026-01-06T08:29"},
                              {"label": "Ngày họp 5M1E", "value": "2025-12-16T15:00"}]
    assert "pic_email_ext" not in facts and "release_date" not in facts

def test_summarize_one_by_manage_code():
    out = summarize_report(FakeClient(), report_id="HB-C04-2512-01")
    llm = out.pop("_llm")
    assert out["found"] is True and out["matched"] == 1
    assert out["reports"][0]["report_id"] == ID
    assert llm == out and "done_steps" in llm["reports"][0]

def test_summarize_not_found():
    out = summarize_report(FakeClient(), report_id="HB-X99-0000-00")
    assert out["found"] is False and "_llm" not in out

def test_summarize_batch_rank_newest_first_and_capped():
    out = summarize_report(FakeClient(), rank="A", limit=9)
    out.pop("_llm")
    assert [r["report_id"] for r in out["reports"]] == ["PCB_5M1E_20260106_0300", ID]
    assert out["matched"] == 2 and out["limit_note"] == SUMMARY_LIMIT_NOTE.format(n=9)
    assert "limit_note" not in summarize_report(FakeClient(), rank="A", limit=5)
    capped = summarize_report(FakeClient(), limit=5)   # 4 fake reports: no cap note
    assert "limit_note" not in capped

def test_summarize_rejects_id_with_filter():
    assert summarize_report(FakeClient(), report_id=ID, rank="A")["error"] == "BAD_ARGS"

def test_summarize_has_no_view():
    assert "_view" not in summarize_report(FakeClient(), report_id=ID)

@pytest.mark.parametrize("question, entities, args", [
    ("Tóm tắt báo cáo HB-C04-2512-01", [], {"report_id": "HB-C04-2512-01"}),
    ("Tóm tắt báo cáo PCB_5M1E_20251216_0119?", [], {"report_id": ID}),
    ("Báo cáo đó đã qua những bước nào, còn thiếu bước nào?", [ID], {"report_id": ID}),
    ("Tóm tắt báo cáo đó", [ID], {"report_id": ID}),
    ("Tóm tắt 5 báo cáo hạng A mới nhất", [], {"limit": 5, "rank": "A"}),
    ("Tóm tắt 9 báo cáo của bộ phận C04 mới nhất", [], {"limit": 5, "department": "C04"}),
    ("Tóm tắt 3 báo cáo mới nhất", [], {"limit": 3}),
])
def test_route_summary(question, entities, args):
    assert plan_tool_calls(question, entities) == [{"tool": "summarize_report", "args": args}]

@pytest.mark.parametrize("question, entities", [
    ("Báo cáo đó đã qua những bước nào, còn thiếu bước nào?", []),
    ("Báo cáo đó đã qua những bước nào?", [ID, "PCB_5M1E_20260106_0200"]),
    ("Tóm tắt 5 báo cáo hạng A và hạng B mới nhất", []),
    ("Tóm tắt 5 báo cáo hạng A tháng 11 mới nhất", []),
    ("Tóm tắt 0 báo cáo mới nhất", []),
])
def test_route_summary_refuses(question, entities):
    assert plan_tool_calls(question, entities) == []

def test_old_routes_unchanged():
    assert plan_tool_calls("Chi tiết báo cáo PCB_5M1E_20251216_0119", []) == []
    assert plan_tool_calls("Báo cáo đó đang chờ bước nào?", [ID]) == []
    assert plan_tool_calls("Tóm tắt báo cáo hạng A", []) == [{"tool": "list_reports", "args": {"rank": "A"}}]

@pytest.mark.parametrize("question, rid", [
    ("Báo cáo PCB_5M1E_20251216_0119 đang thế nào", ID),
    ("Tình hình HB-A01-2601-02 ra sao", "HB-A01-2601-02"),
    ("Báo cáo PCB_5M1E_20251216_0119 xong chưa", ID),
    ("Tiến độ PCB_5M1E_20251216_0119 tới đâu rồi", ID),
    ("Nói ngắn gọn về PCB_5M1E_20251216_0119", ID),
    ("Báo cáo HB-C04-2512-01 còn bao nhiêu bước", "HB-C04-2512-01"),
])
def test_route_summary_about_id(question, rid):
    assert plan_tool_calls(question, []) == [{"tool": "summarize_report", "args": {"report_id": rid}}]

@pytest.mark.parametrize("question", [
    "Chi tiết báo cáo PCB_5M1E_20251216_0119",
    "Mốc thời gian của HB-C04-2512-01",
    "Mốc thời gian HB-C04-2512-01 ra sao",
    "Ai duyệt báo cáo PCB_5M1E_20251216_0119?",
    "Mã bộ phận của HB-C04-2512-01 là gì?",
    "So sánh PCB_5M1E_20251216_0119 với PCB_5M1E_20260106_0200",
])
def test_route_id_questions_stay_refused(question):
    assert plan_tool_calls(question, []) == []

def test_route_two_entities_with_trailing_id_routes_named_id():
    question = "Báo cáo đó đã qua những bước nào PCB_5M1E_20260106_0200"
    assert plan_tool_calls(question, [ID, "PCB_5M1E_20260106_0200"]) == [
        {"tool": "summarize_report", "args": {"report_id": "PCB_5M1E_20260106_0200"}}]

@pytest.mark.parametrize("entities", [[], ["HB-C04-2512-01"]])
def test_route_progress_with_explicit_id_and_entities(entities):
    question = "Báo cáo PCB_5M1E_20251216_0119 đã qua những bước nào, còn thiếu bước nào?"
    assert plan_tool_calls(question, entities) == [
        {"tool": "summarize_report", "args": {"report_id": ID}}]

def test_summary_limit_parity():
    from domain.fivem1e import intents as intents_mod
    from domain.fivem1e.tools import lookup as lookup_mod
    assert intents_mod.SUMMARY_LIMIT == lookup_mod.SUMMARY_LIMIT

def test_summarize_batch_reports_requested():
    out = summarize_report(FakeClient(), rank="A", limit=9)
    llm = out.pop("_llm")
    assert out["requested"] == 9
    assert out["limit_note"] == SUMMARY_LIMIT_NOTE.format(n=9)
    assert llm["requested"] == 9 and llm["limit_note"] == out["limit_note"]

def test_summarize_rejects_non_integer_limit():
    out = summarize_report(FakeClient(), limit="abc")
    assert out["error"] == "BAD_ARGS" and "số nguyên" in out["message"]
