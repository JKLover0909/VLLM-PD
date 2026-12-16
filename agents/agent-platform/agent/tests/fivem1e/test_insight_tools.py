"""Catalog insight tools (Tier B): C8 freshness, C4 bottleneck, C5 step info, C3 stale, C2 division."""
import json

import pytest

from domain.fivem1e import catalog as catalog_module
from domain.fivem1e.catalog import CatalogClient
from domain.fivem1e.guards import nudge_text
from domain.fivem1e.intents import plan_tool_calls
from domain.fivem1e.tools import TOOLS, get_llm_tools_schema
from domain.fivem1e.tools.insight import (
    get_bottleneck_steps,
    get_division_workload,
    get_step_info,
    get_stale_reports,
    get_volume_trend,
)
from fivem1e_fakes import FakeCatalogSession


def as_of(lag=29, status="OK") -> dict:
    return {
        "view": "V_5M1E_DATA_AS_OF", "as_of_date": "2026-11-10", "data_status": status,
        "items": [{"AS_OF_DATE": "2026-11-10", "STATUS": status, "SOURCE_LAG_DAYS": lag}],
    }


STEP_PROGRESS = {
    "view": "V_5M1E_STEP_PROGRESS", "as_of_date": "2026-11-10", "data_status": "OK",
    "total": 3,
    "items": [
        {"REPORT_ID": "PCB_5M1E_20251216_0119", "STEP_ID": "03", "IS_CURRENT": "Y",
         "IS_OPEN": "Y", "DIVISION_NAMES": "FE,MA", "EXECUTORS": "Nguyễn Văn A, Trần B"},
        {"REPORT_ID": "PCB_5M1E_20260106_0200", "STEP_ID": "16", "IS_CURRENT": "Y",
         "IS_OPEN": "Y", "DIVISION_NAMES": "FE", "EXECUTORS": "Nguyễn Văn A"},
        {"REPORT_ID": "PCB_5M1E_20260107_0400", "STEP_ID": "20", "IS_CURRENT": "Y",
         "IS_OPEN": "Y", "DIVISION_NAMES": None, "EXECUTORS": "Lê C"},
    ],
}

REPORT_PROGRESS = {
    "view": "V_5M1E_REPORT_PROGRESS", "as_of_date": "2026-11-10", "data_status": "OK",
    "total": 2,
    "items": [
        {"REPORT_ID": "PCB_5M1E_20251216_0119", "CURRENT_STEP_ID": "16",
         "CURRENT_STEP_NAME": "Bổ sung thông tin", "DAYS_SINCE_LAST_INPUT": 40, "IS_STALE": "Y"},
        {"REPORT_ID": "PCB_5M1E_20260106_0200", "CURRENT_STEP_ID": "12",
         "CURRENT_STEP_NAME": "Kiểm tra", "DAYS_SINCE_LAST_INPUT": 31, "IS_STALE": "Y"},
    ],
}

STEP_PERFORMANCE = {
    "view": "V_5M1E_STEP_PERFORMANCE", "as_of_date": "2026-11-10", "data_status": "OK",
    "total": 3,
    "items": [
        {"STEP_ID": "05", "GROUP_STEP_NAME": "Sản xuất thử", "BOTTLENECK_RANK": 2,
         "STUCK_COUNT": 4, "AVG_STUCK_AGE_DAYS": 22.5, "MAX_STUCK_AGE_DAYS": 40},
        {"STEP_ID": "03", "GROUP_STEP_NAME": "Chuẩn bị", "BOTTLENECK_RANK": 1,
         "STUCK_COUNT": 9, "AVG_STUCK_AGE_DAYS": 25.1, "MAX_STUCK_AGE_DAYS": 55},
        {"STEP_ID": "30", "GROUP_STEP_NAME": "Hoàn tất", "BOTTLENECK_RANK": None,
         "STUCK_COUNT": 0, "AVG_STUCK_AGE_DAYS": None, "MAX_STUCK_AGE_DAYS": None},
    ],
}

STEP_DEF = {
    "view": "V_5M1E_STEP_DEF", "as_of_date": "2026-11-10", "data_status": "OK",
    "total": 2,
    "items": [
        {"STEP_ID": "16", "GROUP_STEP_NAME": "Bổ sung thông tin",
         "TASK_LIST": "Kiểm tra hồ sơ; Bổ sung dữ liệu"},
        {"STEP_ID": "03", "GROUP_STEP_NAME": "Chuẩn bị", "TASK_LIST": "Soạn thảo"},
    ],
}

VOLUME = {
    "view": "V_5M1E_VOLUME_MONTHLY", "as_of_date": "2026-11-10", "data_status": "OK",
    "total": 6,
    "items": [
        {"YEAR_NUM": 2026, "MONTH_NUM": 10, "PERIOD": "2026-10", "REPORT_COUNT": 5,
         "MOM_CHANGE": None, "ROLLING_3M_COUNT": 12},
        {"YEAR_NUM": 2026, "MONTH_NUM": 11, "PERIOD": "2026-11", "REPORT_COUNT": 3,
         "MOM_CHANGE": -2, "ROLLING_3M_COUNT": 9},
        {"YEAR_NUM": 2026, "MONTH_NUM": 9, "PERIOD": "2026-09", "REPORT_COUNT": 7,
         "MOM_CHANGE": 1, "ROLLING_3M_COUNT": 15},
    ],
}


def make_client(lag=29, status="OK", key="k") -> CatalogClient:
    payloads = {
        "data-as-of": as_of(lag, status),
        "step-progress": STEP_PROGRESS,
        "report-progress": REPORT_PROGRESS,
        "step-performance": STEP_PERFORMANCE,
        "step-def": STEP_DEF,
        "volume-monthly": VOLUME,
    }
    return CatalogClient(api_key=key, session=FakeCatalogSession(payloads), ttl_s=300)


def test_division_workload_ranks_divisions_without_person_names():
    out = get_division_workload(make_client())
    assert out["source"] == "catalog"
    assert out["as_of_date"] == "2026-11-10"
    assert out["rows"][0] == {"division": "FE", "reports": 2}
    assert {"division": "MA", "reports": 1} in out["rows"]
    assert {"division": "Không rõ bộ phận", "reports": 1} in out["rows"]
    # R1/Q2: division-level answers never carry person names.
    assert "Nguyễn Văn A" not in json.dumps(out, ensure_ascii=False)
    assert "EXECUTORS" not in json.dumps(out)


def test_division_workload_queries_only_current_open_rows():
    client = make_client()
    get_division_workload(client)
    calls = client.s.calls
    progress_calls = [c for c in calls if c[0] == "step-progress"]
    assert progress_calls == [("step-progress", {"is_current": "Y", "is_open": "Y", "page_size": 500})]


def test_stale_reports_lists_days_and_step():
    out = get_stale_reports(make_client(), limit=1)
    assert out["source"] == "catalog"
    assert out["rows"] == [{
        "report_id": "PCB_5M1E_20251216_0119",
        "current_step": "16",
        "step_name": "Bổ sung thông tin",
        "days_since_last_input": 40,
        "is_stale": "Y",
    }]


def test_bottleneck_steps_sorted_by_rank_without_null_rows():
    out = get_bottleneck_steps(make_client())
    assert [row["bottleneck_rank"] for row in out["rows"]] == [1, 2]
    assert out["rows"][0]["step_id"] == "03"
    assert out["rows"][0]["stuck_count"] == 9
    assert all(row["bottleneck_rank"] is not None for row in out["rows"])


def test_step_info_returns_def_and_missing_note():
    out = get_step_info(16, make_client())
    assert out["rows"][0]["GROUP_STEP_NAME"] == "Bổ sung thông tin"
    assert out["rows"][0]["TASK_LIST"] == "Kiểm tra hồ sơ; Bổ sung dữ liệu"
    missing = get_step_info(9, make_client())
    assert missing["rows"] == []
    assert "bước 09" in missing["note"]


def test_volume_trend_monthly_totals_ascending():
    out = get_volume_trend(make_client(), months=3)
    assert [row["period"] for row in out["rows"]] == ["2026-09", "2026-10", "2026-11"]
    assert out["rows"][2] == {"period": "2026-11", "report_count": 3, "mom_change": -2,
                              "rolling_3m_count": 9}
    assert out["rows"][1]["mom_change"] is None  # grid edge: mom unknown


def test_freshness_note_on_lag_and_bad_status():
    lagged = get_division_workload(make_client(lag=29))
    assert "trễ 29 ngày" in lagged["freshness_note"]
    assert lagged["as_of_date"] == "2026-11-10"
    fresh = get_division_workload(make_client(lag=5))
    assert fresh["freshness_note"] == ""
    # R1: aggregates are system-wide, always labeled as such in the source note.
    assert "toàn hệ thống" in fresh["note"]
    failed = get_stale_reports(make_client(lag=5, status="ASSERT_FAILED"))
    assert "ASSERT_FAILED" in failed["freshness_note"]


def test_freshness_accepts_string_and_float_lag():
    assert "trễ 29 ngày" in get_division_workload(make_client(lag="29"))["freshness_note"]
    assert "trễ 29 ngày" in get_division_workload(make_client(lag=29.0))["freshness_note"]
    assert get_division_workload(make_client(lag="n/a"))["freshness_note"] == ""


def test_catalog_unavailable_on_disabled_or_http_error():
    out = get_division_workload(make_client(key=""))
    assert out == {"error": "catalog_unavailable"}
    broken = CatalogClient(api_key="k", session=FakeCatalogSession({}, status=503), ttl_s=300)
    assert get_stale_reports(broken) == {"error": "catalog_unavailable"}
    assert get_bottleneck_steps(broken) == {"error": "catalog_unavailable"}


def test_insight_tools_hidden_but_registered():
    names = {item["function"]["name"] for item in get_llm_tools_schema()}
    for name in ("get_division_workload", "get_stale_reports", "get_bottleneck_steps",
                 "get_step_info", "get_volume_trend"):
        assert name in TOOLS
        assert name not in names


def test_nudge_names_the_catalog_tools():
    text = nudge_text()
    for name in ("get_division_workload", "get_stale_reports", "get_bottleneck_steps"):
        assert name in text


@pytest.fixture()
def catalog_on(monkeypatch):
    monkeypatch.setattr(catalog_module.config, "CATALOG_API_KEY", "k-test")


def test_routing_division_question_to_catalog(catalog_on):
    assert plan_tool_calls("bộ phận nào giữ nhiều báo cáo nhất", []) == [
        {"tool": "get_division_workload", "args": {}}
    ]
    assert plan_tool_calls("bộ phận nào tồn đọng nhiều nhất", []) == [
        {"tool": "get_division_workload", "args": {}}
    ]


def test_routing_bottleneck_and_stale_questions(catalog_on):
    assert plan_tool_calls("bước nào là điểm nghẽn", []) == [
        {"tool": "get_bottleneck_steps", "args": {}}
    ]
    assert plan_tool_calls("báo cáo nào lâu không cập nhật", []) == [
        {"tool": "get_stale_reports", "args": {}}
    ]


def test_routing_công_đoạn_keeps_web_count(catalog_on):
    assert plan_tool_calls("công đoạn nào có nhiều báo cáo đang chờ", []) == [
        {"tool": "count_reports", "args": {"group_by": "department", "waiting": True}}
    ]
    assert plan_tool_calls("Đếm báo cáo theo công đoạn", []) == [
        {"tool": "count_reports", "args": {"group_by": "department"}}
    ]


def test_routing_falls_back_when_catalog_off():
    assert plan_tool_calls("bộ phận nào tồn đọng nhiều nhất", []) == [
        {"tool": "count_reports", "args": {"group_by": "department", "waiting": True}}
    ]
    assert plan_tool_calls("báo cáo nào lâu không cập nhật", []) == []
    assert plan_tool_calls("bước nào là điểm nghẽn", []) == []


def test_routing_keeps_filtered_and_keyword_questions(catalog_on):
    assert plan_tool_calls("Có bao nhiêu báo cáo ở bộ phận C04?", []) == [
        {"tool": "list_reports", "args": {"department": "C04"}}
    ]
    assert plan_tool_calls("tìm báo cáo về máy ép", []) == [
        {"tool": "search_reports", "args": {"keyword": "may ep"}}
    ]
    assert plan_tool_calls("chi tiết báo cáo PCB_5M1E_20251216_0119", []) == []
