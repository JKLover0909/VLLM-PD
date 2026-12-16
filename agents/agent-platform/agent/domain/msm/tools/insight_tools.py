"""Read-only insight tools: stuck items and group comparison (002 stream B)."""
from __future__ import annotations
from .. import config, rules
from ..insight import compare as _compare
from ..insight.executive_report import build_executive_report
from ..insight.oracle_views import OracleUnavailable
from ..insight.stuck import stuck_items
from ..trace import log
from . import lookup
from .registry import tool
from .views import llm_digest, table_view


@tool("get_executive_report", "Báo cáo điều hành tổng quan hiệu chuẩn và năng lực đo lường")
def get_executive_report(tb, language: str = "vi", _fetcher=None, **kwargs):
    try:
        artifact, pill_targets, digest = build_executive_report(fetcher=_fetcher, language=language)
        return {
            "_artifact": artifact,
            "_pill_targets": pill_targets,
            "_llm": digest,
        }
    except OracleUnavailable as e:
        log("executive_report.oracle_unavailable", error=str(e)[:200])
        msg = "Không thể kết nối cơ sở dữ liệu để lập báo cáo điều hành. Vui lòng thử lại sau."
        return {"error": "ORACLE_UNAVAILABLE", "message": msg, "_llm": msg}


@tool("get_urgent_actions", "Danh mục việc hiệu chuẩn khẩn cấp (ESCALATE, quá hạn, thiếu chứng từ) từ dữ liệu tổng hợp MSM")
def get_urgent_actions(tb, language: str = "vi", _fetcher=None, **kwargs):
    from ..insight.oracle_views import fetch_all_views, OracleUnavailable
    from ..insight.executive_report import build_urgent_actions, analyze_urgent_actions
    fetch = _fetcher or fetch_all_views
    try:
        views = fetch()
        raw_actions = views.get("calibration_action", [])
        table, pills = build_urgent_actions(raw_actions, language=language)
        items_count = len(table.get("rows", []))
        digest = analyze_urgent_actions(raw_actions, language=language)
        return {
            "_view": {"kind": "table", "title": table["title"], "columns": table["columns"], "rows": [[r[c] for c in table["columns"]] for r in table["rows"]], "total": items_count},
            "_pill_targets": pills,
            "_llm": digest,
        }
    except OracleUnavailable as e:
        log("urgent_actions.oracle_unavailable", error=str(e)[:200])
        msg = "Không thể kết nối cơ sở dữ liệu để lấy danh mục việc khẩn cấp."
        return {"error": "ORACLE_UNAVAILABLE", "message": msg, "_llm": msg}


@tool("get_workload_forecast", "Dự báo tải hiệu chuẩn 12 tháng tới từ dữ liệu tổng hợp MSM")
def get_workload_forecast(tb, language: str = "vi", _fetcher=None, **kwargs):
    from ..insight.oracle_views import fetch_all_views, OracleUnavailable
    from ..insight.executive_report import build_forecast_chart, analyze_workload_forecast
    fetch = _fetcher or fetch_all_views
    try:
        views = fetch()
        chart = build_forecast_chart(views.get("calibration_forecast", []), language=language)
        rows = [[r["month"], r["count"]] for r in chart.get("rows", [])]
        digest = analyze_workload_forecast(chart, language=language)
        return {
            "_view": {"kind": "table", "title": chart["title"], "columns": ["Tháng", "Số máy đến hạn"], "rows": rows, "total": len(rows)},
            "_llm": digest,
        }
    except OracleUnavailable as e:
        log("workload_forecast.oracle_unavailable", error=str(e)[:200])
        msg = "Không thể kết nối cơ sở dữ liệu để lấy dự báo tải."
        return {"error": "ORACLE_UNAVAILABLE", "message": msg, "_llm": msg}


@tool("get_stuck_items", "Việc bị kẹt (CHỈ ĐỌC): máy đang hiệu chuẩn quá hạn, Không đạt quá ngày hẹn, "
      "đang hiệu chuẩn mà không có chu kỳ mở, kỳ MSA quá kế hoạch chưa có kết quả — kèm lý do, số ngày trễ, "
      "PIC, bước tiếp theo. KHÔNG dùng cho câu hỏi danh sách máy quá hạn / trễ hạn hiệu chuẩn "
      "(dùng search_machines display_status=Overdue).")
def get_stuck_items(tb):
    items = stuck_items(tb)
    count = len(items)
    return {"count": count, "items": items[:config.ROWS_TO_MODEL],
            "_view": table_view("stuck", items, count, "Việc bị kẹt"),
            "_llm": llm_digest("stuck", items, count)}


@tool("compare_groups", "So sánh/xếp hạng theo bộ phận hoặc người phụ trách (CHỈ ĐỌC): số máy, quá hạn, "
      "sắp hạn, đang hiệu chuẩn, % quá hạn.",
      {"by": {"type": "string", "enum": ["department", "pic"]}})
def compare_groups(tb, by="department"):
    rows = tb.c.rows("MSM_MACHINE_GET_001")
    groups = _compare.compare_groups(rows, by, name_of=tb._name if by == "pic" else None)
    count = len(groups)
    title = "So sánh theo bộ phận" if by == "department" else "So sánh theo người phụ trách"
    return {"by": by, "count": count, "groups": groups[:config.ROWS_TO_MODEL],
            "_view": table_view("compare", groups, count, title),
            "_llm": llm_digest("compare", groups, count)}


@tool(
    "get_department_profile",
    "Hồ sơ bộ phận (CHỈ ĐỌC): số máy, máy quá hạn, việc bị kẹt và kế hoạch MSA trong năm.",
    {
        "department": {"type": "string", "description": "Mã hoặc tên bộ phận (vd: PD, AOI, LASER DRILLING)."},
        "year": {"type": "integer", "description": "Năm kế hoạch MSA (mặc định năm hiện tại)."},
    },
    ["department"],
)
def get_department_profile(tb, department: str, year: int | None = None):
    depts = lookup.departments(tb)
    matched_depts = lookup.match_department(department, depts)
    if not matched_depts:
        return {
            "found": False,
            "department": department,
            "suggestions": lookup.nearest_names(department, depts),
            "message": f"Không tìm thấy bộ phận '{department}'.",
        }
    dept_fold = {d.casefold() for d in matched_depts}
    rows = tb.c.rows("MSM_MACHINE_GET_001")
    dept_rows = [
        r for r in rows
        if {d.strip().casefold() for d in str(r.get("departmentId") or "").split(",")} & dept_fold
    ]
    views = [rules.machine_view(r) for r in dept_rows]
    status_counts: dict[str, int] = {}
    overdue: list[dict] = []
    for v in views:
        st = v.get("displayStatus") or "Unknown"
        status_counts[st] = status_counts.get(st, 0) + 1
        if st == "Overdue":
            overdue.append({
                "machineId": v.get("machineId"),
                "machineName": v.get("machineName"),
                "currentDueDate": v.get("currentDueDate"),
                "pic": v.get("picName") or v.get("pic"),
            })
    mids = {str(r.get("machineId") or "").casefold() for r in dept_rows}
    dept_stuck = [
        item for item in stuck_items(tb)
        if str(item.get("machineId") or "").casefold() in mids
    ]
    target_year = int(year) if year is not None else rules.now().year
    msa_rows = [
        r for r in tb.c.rows("MSA_JUDGE_GET_001", {"year__eq": target_year})
        if str(r.get("machineId") or "").casefold() in mids
    ]
    msa_pass = sum(1 for r in msa_rows if str(r.get("isJudgeOk") or "").upper() == "Y")
    msa_fail = sum(1 for r in msa_rows if str(r.get("isJudgeOk") or "").upper() == "N")
    msa_pending = len(msa_rows) - msa_pass - msa_fail
    return {
        "found": True,
        "department": ", ".join(matched_depts),
        "total_machines": len(dept_rows),
        "active_machines": sum(1 for r in dept_rows if str(r.get("status") or "") == "Active"),
        "status_counts": status_counts,
        "overdue_count": len(overdue),
        "overdue_machines": overdue[:15],
        "stuck_count": len(dept_stuck),
        "stuck_items": dept_stuck[:15],
        "msa_summary": {
            "year": target_year,
            "total": len(msa_rows),
            "pass": msa_pass,
            "fail": msa_fail,
            "pending": msa_pending,
        },
    }
