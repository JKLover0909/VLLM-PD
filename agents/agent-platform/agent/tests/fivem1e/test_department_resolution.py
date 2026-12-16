import pytest
from langgraph.checkpoint.memory import MemorySaver

from domain.fivem1e import context as cx
from domain.fivem1e import fields, reports
from domain.fivem1e.service import Fivem1eService
from domain.fivem1e.tools.lookup import count_reports, list_reports
from fivem1e_fakes import FakeClient, ScriptedLLM, make_report, tool_call

FULL_B01 = "Khoan laser, X-Via / Laser X-Via drilling"
LASER = [
    make_report(f"PCB_5M1E_2026010{i}_0100", f"HB-{dep}-2601-0{i}", "x", department=dep, waiting="07")
    for i, dep in enumerate(("B01", "B01", "B02", "B03"), start=1)
]
AMBIGUOUS_LASER = (
    '"Khoan laser" khớp nhiều bộ phận: Khoan laser, X-Via / Laser X-Via drilling; '
    "Tiền xử lý khoan laser / Laser Pre-treatment; Hậu Xử lý  khoan laser / Laser post-treatment. "
    "Hỏi lại người dùng muốn bộ phận nào, nêu bằng tên (không nêu mã); "
    "sau đó gọi lại với tên đầy đủ hoặc mã trong candidates."
)


@pytest.mark.parametrize("keyword,codes", [
    ("B01", ["B01"]),
    ("b01", ["B01"]),
    (FULL_B01, ["B01"]),
    ("Khoan laser, X-Via", ["B01"]),
    ("  khoan   laser,  x-via ", ["B01"]),
    ("Laser X-Via drilling", ["B01"]),
    ("Khoan laser", ["B01", "B02", "B03"]),
    ("Hậu xử lý khoan laser", ["B03"]),
    ("Mã vạch / barcode", ["C08"]),
    ("Mã vạch", ["C08"]),
    ("Ép", ["C04"]),
    ("Pressing", ["C04"]),
    ("Chụp sáng / Exposing", ["E04", "I05"]),
    ("zzz", []),
    ("", []),
])
def test_department_codes_exact_before_partial(keyword, codes):
    assert fields.department_codes(keyword) == codes


@pytest.mark.parametrize("keyword,codes", [
    ("2", ["2"]),
    ("Nguyên vật liệu", ["3"]),
    ("Thiết bị", ["2", "0.08995053842966072"]),
    ("xyz", []),
])
def test_change_type_codes(keyword, codes):
    assert fields.change_type_codes(keyword) == codes


def test_full_name_and_code_filter_the_same_rows():
    by_code = reports.filter_reports(LASER, department="B01")
    assert len(by_code) == 2
    assert reports.filter_reports(LASER, department=FULL_B01) == by_code
    assert reports.filter_reports(LASER, department="Hậu xử lý khoan laser") == LASER[3:]


def test_raw_code_outside_catalogue_still_matches():
    rows = [make_report("PCB_5M1E_20260101_0100", "HB-Z99-2601-01", "x", department="Z99")]
    assert len(reports.filter_reports(rows, department="Z99")) == 1


def test_count_with_full_name_equals_code():
    a = count_reports(FakeClient(rows=LASER), "waiting_step", department="B01", waiting=True)
    b = count_reports(FakeClient(rows=LASER), "waiting_step", department=FULL_B01, waiting=True)
    assert a["total"] == b["total"] == 2
    assert a["groups"] == b["groups"]


def test_count_with_ambiguous_department_is_structured_error():
    out = count_reports(FakeClient(rows=LASER), "waiting_step", department="Khoan laser", waiting=True)
    assert out == {
        "error": "AMBIGUOUS_FILTER",
        "field": "department",
        "message": AMBIGUOUS_LASER,
        "candidates": [{"code": c, "name": fields.DEPARTMENTS[c]} for c in ("B01", "B02", "B03")],
    }


def test_list_with_ambiguous_change_type_is_structured_error():
    out = list_reports(FakeClient(rows=LASER), change_type="Thiết bị")
    assert out["error"] == "AMBIGUOUS_FILTER"
    assert out["field"] == "change_type"
    assert [c["code"] for c in out["candidates"]] == ["2", "0.08995053842966072"]
    assert "không nêu mã" in out["message"]


def test_ambiguous_filter_loads_no_rows():
    client = FakeClient(rows=LASER)
    count_reports(client, "rank", department="Khoan laser")
    assert client.loads == 0


def test_unknown_keyword_with_no_rows_gets_filter_note():
    out = count_reports(FakeClient(rows=LASER), "rank", department="zzz")
    assert (out["total"], out["filter_note"]) == (
        0, 'Không có bộ phận "zzz" trong danh mục; kiểm tra lại tên bằng lookup_department.')
    assert list(out)[-1] == "filter_note"
    assert list_reports(FakeClient(rows=LASER), change_type="xyz")["filter_note"] == (
        'Không có loại thay đổi "xyz" trong danh mục; kiểm tra lại tên bằng lookup_change_type.')


def test_raw_code_with_rows_gets_no_filter_note():
    rows = [make_report("PCB_5M1E_20260101_0100", "HB-Z99-2601-01", "x", department="Z99")]
    out = list_reports(FakeClient(rows=rows), department="Z99")
    assert out["total"] == 1
    assert "filter_note" not in out
    assert "filter_note" not in count_reports(FakeClient(rows=LASER), "rank", department="B01")


def _scope_of(department: str) -> dict:
    return cx.scope_from_calls([{"tool": "count_reports",
                                 "args": {"group_by": "waiting_step", "department": department, "waiting": True},
                                 "result": {"total": 2}}])


def test_scope_stores_resolved_code():
    assert _scope_of(FULL_B01) == {"department": "B01"}
    assert _scope_of("Ép") == {"department": "C04"}
    assert _scope_of("Z99") == {"department": "Z99"}
    assert cx.scope_from_calls([{"tool": "list_reports", "args": {"change_type": "Nguyên vật liệu"},
                                 "result": {}}]) == {"change_type": "3"}


def test_next_scope_keeps_old_scope_when_every_scope_call_failed():
    ok = {"tool": "list_reports", "args": {"department": "B01"}, "result": {"total": 1}}
    bad = {"tool": "list_reports", "args": {"department": "Khoan laser"}, "result": {"error": "AMBIGUOUS_FILTER"}}
    detail = {"tool": "get_report_detail", "args": {"report_id": "x"}, "result": {"found": True}}
    assert cx.next_scope([bad]) is None
    assert cx.next_scope([detail, bad]) is None
    assert cx.next_scope([bad, ok]) == {"department": "B01"}
    assert cx.next_scope([detail]) == {}


def test_ambiguous_turn_keeps_previous_scope():
    llm = ScriptedLLM([
        {"content": "", "tool_calls": [tool_call("list_reports", {"department": "B01"})]},
        {"content": "Bộ phận này có 0 báo cáo.", "tool_calls": []},
        {"content": "", "tool_calls": [tool_call("list_reports", {"department": "Khoan laser"})]},
        {"content": "Bạn muốn xem bộ phận Khoan laser, X-Via hay Tiền xử lý khoan laser?", "tool_calls": []},
    ])
    svc = Fivem1eService(llm=llm, checkpointer=MemorySaver())
    client = FakeClient()

    svc.ask(client, "u:amb", "Bộ phận Khoan laser, X-Via có báo cáo nào?")
    svc.ask(client, "u:amb", "Còn bộ phận Khoan laser thì sao?")

    values = svc.get_graph_for_client(client).get_state({"configurable": {"thread_id": "u:amb"}}).values
    assert values["executed_tools"][-1]["result"]["error"] == "AMBIGUOUS_FILTER"
    assert values["scope"] == {"department": "B01"}
