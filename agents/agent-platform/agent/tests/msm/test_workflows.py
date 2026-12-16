import datetime as dt

import pytest

from domain.msm.workflows import MAX_BRANCHES, READ_WHITELIST, plan_workflow

S = {"tool": "get_stuck_items", "args": {}}
OVERDUE = {"tool": "search_machines", "args": {"display_status": "Overdue"}}


def cmp(by):
    return {"tool": "compare_groups", "args": {"by": by}}


def det(m):
    return {"tool": "get_machine_detail", "args": {"machine_id": m}}


@pytest.mark.parametrize("text,linked,expected", [
    ("có việc gì bị kẹt không", [], [S]),
    ("máy nào đang tồn đọng", [], [S]),
    ("so sánh các bộ phận", [], [cmp("department")]),
    ("bộ phận nào nhiều máy quá hạn nhất", [], [cmp("department")]),
    ("ai đang phụ trách nhiều máy quá hạn nhất", [], [cmp("pic")]),
    ("so sánh May11 và May9", ["May11", "May9"], [det("May11"), det("May9")]),
    ("chi tiết HA-06-01 và May14", ["HA-06-01", "May14"], [det("HA-06-01"), det("May14")]),
    ("máy quá hạn và việc bị kẹt", [], [S, OVERDUE]),
    ("tổng quan và so sánh theo bộ phận", [], [cmp("department"), {"tool": "get_overview", "args": {}}]),
    ("có việc gì bị kẹt không, và bộ phận nào nhiều máy quá hạn nhất", [],
     [S, cmp("department"), OVERDUE]),
    ("máy May11 đang ở bước nào", ["May11"], None),
    ("thêm thiết bị mới", [], None),
    ("phán định May11 đạt", ["May11"], None),
    ("nhập hiệu chuẩn May9 và May11", ["May9", "May11"], None),
    ("kết quả hiệu chuẩn May11", ["May11"], None),
    ("xin chào", [], None),
    ("Hai máy này thế nào", [], None),
    ("Xem tổng quan", [], None),
    ("Bản tin hôm nay của tôi có gì?", [], None),
    ("Những máy nào đang quá hạn hiệu chuẩn? Ai phụ trách từng máy?", [], None),
    ("Kế hoạch hiệu chuẩn tháng 11/2026 gồm những máy nào?", [], None),
    ("mấy cái máy trễ hạn hiệu chuẩn là của ai quản lý vậy", [], None),
    ("máy sắp đến hạn và kế hoạch hiệu chuẩn tháng này", [],
     [{"tool": "search_machines", "args": {"due_within_days": 30}},
      {"tool": "get_calibration_plan", "args": {"month": "2026-11"}}]),
    ("kế hoạch MSA năm nay và việc MSA nào đang trễ", [],
     [S, {"tool": "get_msa_plan", "args": {"year": 2026}}]),
    ("bản tin hôm nay và việc bị kẹt", [], [S, {"tool": "get_daily_digest", "args": {}}]),
    ("so sánh bộ phận và danh sách máy đang hiệu chuẩn", [],
     [cmp("department"), {"tool": "search_machines", "args": {"display_status": "In progress"}}]),
])
def test_plan_workflow(text, linked, expected):
    assert plan_workflow(text, linked, today=dt.date(2026, 11, 4)) == expected


def test_at_most_four_branches():
    out = plan_workflow("so sánh A1 A2 A3 A4 A5", ["A1", "A2", "A3", "A4", "A5"])
    assert len(out) == MAX_BRANCHES == 4


def test_every_planned_tool_is_whitelisted():
    for text in ("có việc gì bị kẹt không, và bộ phận nào nhiều máy quá hạn nhất",
                 "tổng quan và so sánh theo bộ phận, kèm máy sắp đến hạn"):
        assert all(step["tool"] in READ_WHITELIST for step in plan_workflow(text, []))


@pytest.mark.parametrize("text", [
    "so sánh các bộ phận tháng trước",
    "so sánh các bộ phận năm 2025",
    "bộ phận nào nhiều máy quá hạn nhất tuần trước",
    "báo cáo điều hành tháng trước",
    "so sánh các bộ phận tháng này",
    "tổng quan năm nay",
])
def test_plan_workflow_rejects_unapplied_time_qualifiers(text):
    assert plan_workflow(text, [], today=dt.date(2026, 11, 4)) is None


def test_plan_workflow_keeps_consumed_time_qualifiers():
    today = dt.date(2026, 11, 4)
    assert plan_workflow("kế hoạch hiệu chuẩn tháng này và việc bị kẹt", [], today=today) == [
        {"tool": "get_stuck_items", "args": {}},
        {"tool": "get_calibration_plan", "args": {"month": "2026-11"}},
    ]
    assert plan_workflow("kế hoạch MSA năm nay và việc MSA nào đang trễ", [], today=today) == [
        {"tool": "get_stuck_items", "args": {}},
        {"tool": "get_msa_plan", "args": {"year": 2026}},
    ]

