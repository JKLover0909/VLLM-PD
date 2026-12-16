"""System-wide catalog insight tools (Tier B, design 2026-11-25: C8/C4/C5/C3/C2/C6).

Every tool answers from the catalog API aggregates: ``{rows, as_of_date, freshness_note,
note, source: "catalog"}`` or ``{error: "catalog_unavailable"}``. Aggregates cover the whole
system, never just the signed-in user's reports (R1) and never per-report joins with the web
table (R3). Division-level answers carry no person names (Q2). These tools are registered
``hidden``: deterministic intents route them; the LLM schema stays fixed.
"""
from __future__ import annotations

from typing import Any

from ..catalog import CatalogClient
from .registry import tool

FRESH_LAG_DAYS = 23
# R1: catalog aggregates are system-wide; every answer says so.
SOURCE_NOTE = (
    "Số liệu tổng hợp toàn hệ thống từ catalog 5M1E, không chỉ gồm báo cáo bạn được xem "
    "trên web."
)


_SHARED: CatalogClient | None = None


def _shared_catalog() -> CatalogClient:
    """One client per process: its TTL cache serves every insight call."""
    global _SHARED
    if _SHARED is None:
        _SHARED = CatalogClient()
    return _SHARED


def _finish(payload: dict, rows: list[dict], note: str = "") -> dict:
    """Common result with C8 freshness: one sentence when lag >= 23 days or status != OK."""
    lag = payload.get("source_lag_days")
    status = payload.get("data_status")
    as_of = payload.get("as_of_date")
    try:
        lag_days = float(lag)  # the catalog may send the lag as int, float or JSON string
    except (TypeError, ValueError):
        lag_days = None
    if lag_days is not None and lag_days >= FRESH_LAG_DAYS:
        fresh = f"Dữ liệu catalog cập nhật đến {as_of}, trễ {int(lag_days)} ngày so với thao tác gần nhất."
    elif status not in (None, "OK"):
        fresh = f"Dữ liệu catalog cập nhật đến {as_of}, trạng thái nguồn {status}."
    else:
        fresh = ""
    out: dict[str, Any] = {
        "rows": rows,
        "as_of_date": as_of,
        "freshness_note": fresh,
        "note": f"{SOURCE_NOTE} {note}".strip(),
        "source": "catalog",
    }
    return out


def _get(row: dict, name: str) -> Any:
    """Row read tolerant to key case: the live catalog sends lowercase snake_case
    keys, while older tests/fakes use UPPERCASE. Exact lowercase wins first."""
    if name in row:
        return row[name]
    wanted = name.upper()
    for key, value in row.items():
        if key.upper() == wanted:
            return value
    return None


def _safe(run) -> dict:
    """CatalogDisabled / HTTP / parse errors all degrade to one answer, never crash the turn."""
    try:
        return run()
    except Exception:  # noqa: BLE001
        return {"error": "catalog_unavailable"}


@tool(
    name="get_division_workload",
    description=(
        "Bảng xếp hạng bộ phận tổ chức (FE/MA/PD/...) theo số báo cáo đang mở mà bộ phận đang "
        "giữ (bước hiện tại thuộc bộ phận đó), từ catalog toàn hệ thống. Dùng cho câu "
        "'bộ phận nào giữ/tồn đọng nhiều báo cáo nhất'."
    ),
    parameters={
        "type": "object",
        "properties": {
            "limit": {"type": "integer", "description": "Số bộ phận tối đa trả về (mặc định 13)."},
        },
        "required": [],
    },
    hidden=True,
)
def get_division_workload(catalog: CatalogClient | None = None, limit: int = 13) -> dict[str, Any]:
    client = catalog or _shared_catalog()

    def run() -> dict:
        payload = client.get("step-progress", is_current="Y", is_open="Y", page_size=500)
        counts: dict[str, set[str]] = {}
        unknown: set[str] = set()
        for row in payload["rows"]:
            rid = str(_get(row, "REPORT_ID") or "")
            divisions = [d.strip() for d in str(_get(row, "DIVISION_NAMES") or "").split(",")
                         if d.strip()]
            if divisions:
                for division in divisions:
                    counts.setdefault(division, set()).add(rid)
            else:
                unknown.add(rid)
        ranked = [{"division": division, "reports": len(rids)}
                  for division, rids in sorted(counts.items(), key=lambda kv: (-len(kv[1]), kv[0]))]
        if unknown:
            ranked.append({"division": "Không rõ bộ phận", "reports": len(unknown)})
        return _finish(payload, ranked[: max(1, int(limit or 13))])

    return _safe(run)


@tool(
    name="get_stale_reports",
    description=(
        "Danh sách báo cáo đang mở lâu không có thao tác mới nhất, kèm bước hiện tại và số ngày "
        "từ lần nhập cuối (theo as-of của catalog). Dùng cho câu 'báo cáo nào lâu không cập nhật'."
    ),
    parameters={
        "type": "object",
        "properties": {
            "limit": {"type": "integer", "description": "Số báo cáo tối đa trả về (mặc định 10)."},
        },
        "required": [],
    },
    hidden=True,
)
def get_stale_reports(catalog: CatalogClient | None = None, limit: int = 10) -> dict[str, Any]:
    client = catalog or _shared_catalog()

    def run() -> dict:
        payload = client.get(
            "report-progress",
            is_open="Y", is_draft="N", is_deleted="N",
            order_by="days_since_last_input", order="desc",
            page_size=500,
        )
        rows = [{
            "report_id": _get(row, "REPORT_ID"),
            "current_step": _get(row, "CURRENT_STEP_ID"),
            "step_name": _get(row, "CURRENT_STEP_NAME"),
            "days_since_last_input": _get(row, "DAYS_SINCE_LAST_INPUT"),
            "is_stale": _get(row, "IS_STALE"),
        } for row in payload["rows"]]
        return _finish(payload, rows[: max(1, int(limit or 10))])

    return _safe(run)


@tool(
    name="get_bottleneck_steps",
    description=(
        "Xếp hạng công đoạn (bước) là điểm nghẽn hiện nay theo số báo cáo đang mở đứng chờ ở "
        "bước đó (stuck count) và tuổi kẹt trung bình. Dùng cho câu 'bước nào là điểm nghẽn', "
        "'bước nào bị kẹt nhiều nhất'."
    ),
    parameters={
        "type": "object",
        "properties": {
            "limit": {"type": "integer", "description": "Số bước tối đa trả về (mặc định 5)."},
        },
        "required": [],
    },
    hidden=True,
)
def get_bottleneck_steps(catalog: CatalogClient | None = None, limit: int = 5) -> dict[str, Any]:
    client = catalog or _shared_catalog()

    def run() -> dict:
        payload = client.get("step-performance", page_size=100)
        ranked = [row for row in payload["rows"] if _get(row, "BOTTLENECK_RANK") is not None]
        ranked.sort(key=lambda row: (_get(row, "BOTTLENECK_RANK"), str(_get(row, "STEP_ID"))))
        rows = [{
            "bottleneck_rank": _get(row, "BOTTLENECK_RANK"),
            "step_id": _get(row, "STEP_ID"),
            "step_name": _get(row, "GROUP_STEP_NAME"),
            "stuck_count": _get(row, "STUCK_COUNT"),
            "avg_stuck_age_days": _get(row, "AVG_STUCK_AGE_DAYS"),
            "max_stuck_age_days": _get(row, "MAX_STUCK_AGE_DAYS"),
        } for row in ranked]
        return _finish(payload, rows[: max(1, int(limit or 5))])

    return _safe(run)


@tool(
    name="get_step_info",
    description=(
        "Định nghĩa một bước trong quy trình 5M1E: tên nhóm bước và danh sách task, từ catalog. "
        "Dùng cho câu 'bước 16 là gì', 'bước 03 gồm những việc nào'."
    ),
    parameters={
        "type": "object",
        "properties": {
            "step_id": {"type": "integer", "description": "Số bước, từ 1 đến 30."},
        },
        "required": ["step_id"],
    },
    hidden=True,
)
def get_step_info(step_id: int, catalog: CatalogClient | None = None) -> dict[str, Any]:
    try:
        n = int(step_id)
    except (TypeError, ValueError):
        return {"error": "BAD_ARGS", "message": "step_id phải là số bước từ 1 đến 30"}
    if not 1 <= n <= 30:
        return {"error": "BAD_ARGS", "message": "step_id phải là số bước từ 1 đến 30"}
    client = catalog or _shared_catalog()

    def run() -> dict:
        payload = client.get("step-def")
        sid = f"{n:02d}"
        rows = [row for row in payload["rows"] if str(_get(row, "STEP_ID")) == sid]
        note = "" if rows else f"Không tìm thấy định nghĩa bước {sid} trong catalog."
        return _finish(payload, rows, note=note)

    return _safe(run)


@tool(
    name="get_volume_trend",
    description=(
        "Số báo cáo lập theo tháng (tổng các loại thay đổi), kèm mức đổi so với tháng trước và "
        "tổng 3 tháng cuốn chiếu, từ catalog. Dùng cho câu so sánh lượng báo cáo giữa các tháng."
    ),
    parameters={
        "type": "object",
        "properties": {
            "months": {"type": "integer", "description": "Số tháng gần nhất trả về (mặc định 6)."},
        },
        "required": [],
    },
    hidden=True,
)
def get_volume_trend(catalog: CatalogClient | None = None, months: int = 6) -> dict[str, Any]:
    client = catalog or _shared_catalog()

    def run() -> dict:
        payload = client.get("volume-monthly", page_size=500)
        by_period: dict[tuple[int, int], dict] = {}
        for row in payload["rows"]:
            key = (int(_get(row, "YEAR_NUM") or 0), int(_get(row, "MONTH_NUM") or 0))
            cell = by_period.setdefault(key, {
                "period": str(_get(row, "PERIOD") or f"{key[0]}-{key[1]:02d}"),
                "report_count": 0, "mom_change": 0, "mom_known": True, "rolling_3m_count": 0,
            })
            cell["report_count"] += int(_get(row, "REPORT_COUNT") or 0)
            mom = _get(row, "MOM_CHANGE")
            if mom is None:
                cell["mom_known"] = False
            else:
                cell["mom_change"] += int(mom)
            cell["rolling_3m_count"] += int(_get(row, "ROLLING_3M_COUNT") or 0)
        ordered = sorted(by_period.items())[-max(1, min(int(months or 6), 24)):]
        rows = [{
            "period": cell["period"],
            "report_count": cell["report_count"],
            "mom_change": cell["mom_change"] if cell["mom_known"] else None,
            "rolling_3m_count": cell["rolling_3m_count"],
        } for _, cell in ordered]
        return _finish(payload, rows)

    return _safe(run)
