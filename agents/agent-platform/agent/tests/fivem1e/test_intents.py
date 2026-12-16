import json

import pytest

from domain.fivem1e import catalog as catalog_module
from domain.fivem1e.intents import as_tool_calls, plan_tool_calls

POSITIVE = [
    ("Đếm báo cáo theo hạng", [("count_reports", {"group_by": "rank"})]),
    ("Thống kê báo cáo theo bộ phận", [("count_reports", {"group_by": "department"})]),
    ("Đếm báo cáo theo loại thay đổi", [("count_reports", {"group_by": "change_type"})]),
    ("Có bao nhiêu báo cáo có DRBFM?", [("count_reports", {"group_by": "drbfm"})]),
    ("Đếm số báo cáo có báo khách hàng", [("count_reports", {"group_by": "customer_report"})]),
    ("Thống kê báo cáo theo bước đang chờ", [("count_reports", {"group_by": "waiting_step"})]),
    ("Số lượng báo cáo theo phòng ban", [("count_reports", {"group_by": "department"})]),
    ("Thống kê bộ phận", [("count_reports", {"group_by": "department"})]),
    ("Đếm báo cáo theo hạng và DRBFM",
     [("count_reports", {"group_by": "drbfm"}), ("count_reports", {"group_by": "rank"})]),
    ("Có bao nhiêu báo cáo?", [("count_reports", {"group_by": "rank"})]),
    ("Tổng số báo cáo là bao nhiêu", [("count_reports", {"group_by": "rank"})]),
    ("Liệt kê báo cáo hạng B", [("list_reports", {"rank": "B"})]),
    ("Danh sách báo cáo hạng A", [("list_reports", {"rank": "A"})]),
    ("Những báo cáo nào thuộc hạng a?", [("list_reports", {"rank": "A"})]),
    ("Báo cáo nào đang chờ bước 16?", [("list_reports_by_step", {"step_id": 16, "status": "1"})]),
    ("Liệt kê báo cáo đang chờ ở bước số 3", [("list_reports_by_step", {"step_id": 3, "status": "1"})]),
    ("Danh sách báo cáo đã xong bước 12", [("list_reports_by_step", {"step_id": 12, "status": "2"})]),
    ("Báo cáo nào bỏ qua bước 11", [("list_reports_by_step", {"step_id": 11, "status": "3"})]),
    ("Liệt kê báo cáo hạng B đang chờ bước 12", [("list_reports", {"rank": "B", "waiting_step": "12"})]),
    ("Liệt kê báo cáo của bộ phận C04", [("list_reports", {"department": "C04"})]),
    ("Danh sách báo cáo phòng ban mã j01", [("list_reports", {"department": "J01"})]),
    ("Liệt kê báo cáo loại thay đổi 2", [("list_reports", {"change_type": "2"})]),
    ("Tìm báo cáo về Hot press", [("search_reports", {"keyword": "hot press"})]),
    ("Tìm các báo cáo liên quan đến vật liệu nhựa?", [("search_reports", {"keyword": "vat lieu nhua"})]),
    ("Tra cứu báo cáo có nội dung máy mới", [("search_reports", {"keyword": "may moi"})]),
    ("Tìm theo từ khóa làm sạch", [("search_reports", {"keyword": "lam sach"})]),
    ("Cho tôi xem báo cáo mới nhất", [("search_reports", {"keyword": ""})]),
    ("Các báo cáo mới nhất là gì?", [("search_reports", {"keyword": ""})]),
    ("Tìm báo cáo về Router", [("search_reports", {"keyword": "router"})]),
    ("Bao nhiêu báo cáo hạng B đang chờ bước 16?", [("list_reports", {"rank": "B", "waiting_step": "16"})]),
    ("bao nhiêu báo cáo hạng B đang chờ bước 16", [("list_reports", {"rank": "B", "waiting_step": "16"})]),
    ("Đếm báo cáo hạng B bước 16", [("list_reports", {"rank": "B", "waiting_step": "16"})]),
    ("Có bao nhiêu báo cáo ở bộ phận C04?", [("list_reports", {"department": "C04"})]),
    ("Có bao nhiêu báo cáo đang chờ bước 16?", [("list_reports_by_step", {"step_id": 16, "status": "1"})]),
]

NEGATIVE = [
    "Xin chào",
    "Bạn làm được gì?",
    "Bạn có thể đếm báo cáo theo hạng không?",
    "Thời tiết hôm nay thế nào?",
    "' OR '1'='1",
    "Báo cáo do ai duyệt?",
    "Chi tiết báo cáo PCB_5M1E_20251216_0119",
    "Đếm báo cáo giống PCB_5M1E_20251216_0119",
    "Tìm báo cáo HB-C04-2512-01",
    "Cái thứ 2 đang chờ bước nào?",
    "Báo cáo đó đang chờ bước nào?",
    "Bước 16 tên là gì?",
    "Cho xem báo cáo",
    "Còn gì mới không?",
    "Có gì cần tôi xử lý không?",
    "Ở câu đầu tiên tôi hỏi về báo cáo nào?",
    "Báo cáo nào đang chậm tiến độ?",
    "Mã bộ phận C04 là gì?",
    "Hàng tồn kho bao nhiêu?",
    "Tìm báo cáo tương tự",
    "Tìm báo cáo về ?",
    "Đếm báo cáo",
    "Liệt kê báo cáo hạng B đã xong bước 12",
    "Liệt kê báo cáo hạng B bước 35",
    "Liệt kê báo cáo bước 35",
    "Tìm báo cáo về hạng A của máy hot press",
    "Liệt kê báo cáo hạng B bộ phận Ép",
    "Liệt kê báo cáo hạng B có DRBFM",
    "Liệt kê báo cáo hạng A và hạng B",
    "Liệt kê báo cáo hạng B đang chờ",
    "Đếm báo cáo hạng B đang chờ bước nào",
]

BROAD = [
    ("Cho xem báo cáo", [("search_reports", {"keyword": ""})]),
    ("Danh sách báo cáo", [("search_reports", {"keyword": ""})]),
    ("Báo cáo nào đang chờ?", [("count_reports", {"group_by": "waiting_step"})]),
    ("Có gì cần tôi xử lý không?", [("count_reports", {"group_by": "waiting_step"})]),
    ("Đếm báo cáo theo hạng", [("count_reports", {"group_by": "rank"})]),
    ("Còn gì mới không?", []),
    ("Ở câu đầu tiên tôi hỏi về báo cáo nào?", []),
    ("Chi tiết báo cáo PCB_5M1E_20251216_0119", []),
    ("Liệt kê báo cáo hạng B đã xong bước 12", []),
    ("Xem báo cáo hạng B tháng 12", []),
]


def _pairs(specs: list[dict]) -> list[tuple[str, dict]]:
    return [(spec["tool"], spec["args"]) for spec in specs]


@pytest.mark.parametrize("question,expected", POSITIVE)
def test_plans_tool_calls_for_count_list_search(question, expected):
    assert _pairs(plan_tool_calls(question, [])) == expected


@pytest.mark.parametrize("question", NEGATIVE)
def test_plans_nothing_for_other_questions(question):
    assert plan_tool_calls(question, []) == []


@pytest.mark.parametrize("question,expected", BROAD)
def test_broad_rules_only_for_guard(question, expected):
    assert _pairs(plan_tool_calls(question, [], broad=True)) == expected


def test_followup_with_entities_is_not_planned():
    ids = ["PCB_5M1E_20260106_0200", "PCB_5M1E_20260107_0400"]
    assert plan_tool_calls("Cái thứ 2 thuộc hạng nào?", ids) == []
    assert plan_tool_calls("Liệt kê báo cáo hạng B", ids) == [
        {"tool": "list_reports", "args": {"rank": "B"}}
    ]


def test_as_tool_calls_shape():
    calls = as_tool_calls(
        [{"tool": "count_reports", "args": {"group_by": "rank"}},
         {"tool": "search_reports", "args": {"keyword": "máy"}}],
        "route",
    )
    assert calls == [
        {"id": "call_route_0_count_reports", "type": "function",
         "function": {"name": "count_reports", "arguments": '{"group_by": "rank"}'}},
        {"id": "call_route_1_search_reports", "type": "function",
         "function": {"name": "search_reports", "arguments": json.dumps({"keyword": "máy"}, ensure_ascii=False)}},
    ]


# --- Tier B rev2 routes (design §6: placed before the early guards) ---

def test_route_lot_id_to_search_by_field():
    assert plan_tool_calls("báo cáo có Lot_Id L2311-01", []) == [
        {"tool": "search_by_field", "args": {"field": "Lot_Id", "value": "l2311-01"}}
    ]
    assert plan_tool_calls("báo cáo có lot L2311", []) == [
        {"tool": "search_by_field", "args": {"field": "Lot_Id", "value": "l2311"}}
    ]


def test_route_maker_and_product_to_search_by_field():
    assert plan_tool_calls("báo cáo maker ABC", []) == [
        {"tool": "search_by_field", "args": {"field": "Maker", "value": "abc"}}
    ]
    assert plan_tool_calls("báo cáo mã sản phẩm PE3-001", []) == [
        {"tool": "search_by_field", "args": {"field": "Applicable_Product_Code", "value": "pe3-001"}}
    ]
    assert plan_tool_calls("báo cáo Report_Rank A", []) == [
        {"tool": "search_by_field", "args": {"field": "Report_Rank", "value": "a"}}
    ]


def test_route_field_meaning():
    assert plan_tool_calls("Report_Rank nghĩa là gì", []) == [
        {"tool": "explain_field", "args": {"field": "report_rank"}}
    ]
    assert plan_tool_calls("trường Approve_Changes_2 là gì", []) == [
        {"tool": "explain_field", "args": {"field": "approve_changes_2"}}
    ]
    # generic "là gì" without a field token stays unrouted
    assert plan_tool_calls("báo cáo mới nhất là gì", []) == [
        {"tool": "search_reports", "args": {"keyword": ""}}
    ]


def test_route_keyword_search_keeps_priority_over_field_routes():
    assert plan_tool_calls("tìm báo cáo về lot L2311", []) == [
        {"tool": "search_reports", "args": {"keyword": "lot l2311"}}
    ]


def test_field_meaning_without_underscore_token_does_not_crash():
    # EGM regression: "trường X là gì" with no snake_case token must fall through, not crash.
    assert plan_tool_calls("Trường Department là gì?", []) == []
    assert plan_tool_calls("Trường này là gì?", []) == []


def test_route_step_name_to_step_info(monkeypatch):
    monkeypatch.setattr(catalog_module.config, "CATALOG_API_KEY", "k-test")
    assert plan_tool_calls("bước 16 là gì", []) == [
        {"tool": "get_step_info", "args": {"step_id": 16}}
    ]
    assert plan_tool_calls("bước 16 tên là gì", []) == [
        {"tool": "get_step_info", "args": {"step_id": 16}}
    ]


def test_route_step_name_falls_back_when_catalog_off():
    assert plan_tool_calls("bước 16 là gì", []) == []


def test_route_month_compare_to_volume_trend(monkeypatch):
    monkeypatch.setattr(catalog_module.config, "CATALOG_API_KEY", "k-test")
    assert plan_tool_calls("tháng này so với tháng trước", []) == [
        {"tool": "get_volume_trend", "args": {"months": 2}}
    ]
    assert plan_tool_calls("báo cáo tháng này so với tháng trước", []) == [
        {"tool": "get_volume_trend", "args": {"months": 2}}
    ]


def test_route_month_compare_falls_back_when_catalog_off():
    assert plan_tool_calls("tháng này so với tháng trước", []) == []


def test_route_filtered_step_and_status_questions_keep_web_routes(monkeypatch):
    monkeypatch.setattr(catalog_module.config, "CATALOG_API_KEY", "k-test")
    assert plan_tool_calls("Báo cáo nào đang chờ bước 16?", []) == [
        {"tool": "list_reports_by_step", "args": {"step_id": 16, "status": "1"}}
    ]
    assert plan_tool_calls("Có bao nhiêu báo cáo ở bộ phận C04?", []) == [
        {"tool": "list_reports", "args": {"department": "C04"}}
    ]
