"""Live-key regression: catalog API returns lowercase snake_case row keys (hotfix 2026-11-25).

The original tests used UPPERCASE fakes, so every tool read ``row.get("REPORT_ID")``-style
keys that never exist on the live wire and returned empty rows. These tests replay real
lowercase samples from ``192.168.10.14:8765``.
"""
from domain.fivem1e.catalog import CatalogClient
from domain.fivem1e.tools.insight import (
    get_bottleneck_steps,
    get_division_workload,
    get_step_info,
    get_stale_reports,
    get_volume_trend,
)
from fivem1e_fakes import FakeCatalogSession


# Real live samples: row keys are lowercase snake_case.
STEP_PROGRESS_LIVE = {
    "view": "V_5M1E_STEP_PROGRESS", "as_of_date": "2026-11-25", "data_status": "OK",
    "total": 2,
    "items": [
        {"report_id": "PCB_5M1E_20251216_0119", "step_id": "03", "is_current": "Y",
         "is_open": "Y", "division_names": "PE", "executors": "Nguyễn Văn A"},
        {"report_id": "PCB_5M1E_20260106_0200", "step_id": "16", "is_current": "Y",
         "is_open": "Y", "division_names": None, "executors": "Trần B"},
    ],
}

REPORT_PROGRESS_LIVE = {
    "view": "V_5M1E_REPORT_PROGRESS", "as_of_date": "2026-11-25", "data_status": "OK",
    "total": 1,
    "items": [
        {"report_id": "PCB_5M1E_20251216_0119", "days_since_last_input": 40,
         "is_stale": "Y", "current_step_id": "16", "current_step_name": "Bổ sung thông tin"},
    ],
}

STEP_PERFORMANCE_LIVE = {
    "view": "V_5M1E_STEP_PERFORMANCE", "as_of_date": "2026-11-25", "data_status": "OK",
    "total": 2,
    "items": [
        {"step_id": "03", "group_step_name": "Chuẩn bị", "bottleneck_rank": 1,
         "stuck_count": 13, "avg_stuck_age_days": 25.1, "max_stuck_age_days": 55},
        {"step_id": "05", "group_step_name": "Sản xuất thử", "bottleneck_rank": 2,
         "stuck_count": 4, "avg_stuck_age_days": 22.5, "max_stuck_age_days": 40},
    ],
}

STEP_DEF_LIVE = {
    "view": "V_5M1E_STEP_DEF", "as_of_date": "2026-11-25", "data_status": "OK",
    "total": 1,
    "items": [
        {"step_id": "16", "group_step_name": "Bổ sung thông tin",
         "task_list": "Kiểm tra hồ sơ; Bổ sung dữ liệu"},
    ],
}

VOLUME_MONTHLY_LIVE = {
    "view": "V_5M1E_VOLUME_MONTHLY", "as_of_date": "2026-11-25", "data_status": "OK",
    "total": 2,
    "items": [
        {"year_num": 2026, "month_num": 10, "period": "2026-10", "report_count": 5,
         "mom_change": None, "rolling_3m_count": 12},
        {"year_num": 2026, "month_num": 11, "period": "2026-11", "report_count": 3,
         "mom_change": -2, "rolling_3m_count": 9},
    ],
}


def make_live_client() -> CatalogClient:
    payloads = {
        "data-as-of": {
            "view": "V_5M1E_DATA_AS_OF", "as_of_date": "2026-11-25", "data_status": "OK",
            "items": [{"as_of_date": "2026-11-25", "status": "OK", "source_lag_days": 5}],
        },
        "step-progress": STEP_PROGRESS_LIVE,
        "report-progress": REPORT_PROGRESS_LIVE,
        "step-performance": STEP_PERFORMANCE_LIVE,
        "step-def": STEP_DEF_LIVE,
        "volume-monthly": VOLUME_MONTHLY_LIVE,
    }
    return CatalogClient(api_key="k", session=FakeCatalogSession(payloads), ttl_s=300)


def test_division_workload_reads_lowercase_keys():
    out = get_division_workload(make_live_client())
    assert out["rows"] == [
        {"division": "PE", "reports": 1},
        {"division": "Không rõ bộ phận", "reports": 1},
    ]
    assert out["as_of_date"] == "2026-11-25"


def test_stale_reports_reads_lowercase_keys():
    out = get_stale_reports(make_live_client())
    assert out["rows"] == [{
        "report_id": "PCB_5M1E_20251216_0119",
        "current_step": "16",
        "step_name": "Bổ sung thông tin",
        "days_since_last_input": 40,
        "is_stale": "Y",
    }]


def test_bottleneck_steps_reads_lowercase_keys():
    out = get_bottleneck_steps(make_live_client())
    assert [row["bottleneck_rank"] for row in out["rows"]] == [1, 2]
    assert out["rows"][0] == {
        "bottleneck_rank": 1, "step_id": "03", "step_name": "Chuẩn bị",
        "stuck_count": 13, "avg_stuck_age_days": 25.1, "max_stuck_age_days": 55,
    }


def test_step_info_reads_lowercase_keys():
    out = get_step_info(16, make_live_client())
    assert out["rows"] == [{
        "step_id": "16", "group_step_name": "Bổ sung thông tin",
        "task_list": "Kiểm tra hồ sơ; Bổ sung dữ liệu",
    }]


def test_volume_trend_reads_lowercase_keys():
    out = get_volume_trend(make_live_client(), months=2)
    assert [row["period"] for row in out["rows"]] == ["2026-10", "2026-11"]
    assert out["rows"][0] == {"period": "2026-10", "report_count": 5, "mom_change": None,
                              "rolling_3m_count": 12}
    assert out["rows"][1] == {"period": "2026-11", "report_count": 3, "mom_change": -2,
                              "rolling_3m_count": 9}
