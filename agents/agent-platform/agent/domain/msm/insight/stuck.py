"""Code-computed list of overdue calibration and MSA work."""
from __future__ import annotations

import concurrent.futures
import datetime as dt

from .. import actions, rules
from ..client import MsmApiError
from ..trace import log
from .digest import _calib_step

def _stage(open_row):
    if not open_row.get("calibrationUnit"):
        return "chờ nhập hiệu chuẩn"
    if open_row.get("isDraft") == "Y":
        return "phán định nháp — chờ chốt chính thức"
    return "chờ phán định"


def stuck_items(tb, today: dt.date | None = None) -> list[dict]:
    today = today or rules.now().date()
    machines = tb.c.rows("MSM_MACHINE_GET_001")
    by_id = {m.get("machineId"): m for m in machines if m.get("machineId")}

    def inspect(machine):
        mid = machine.get("machineId")
        try:
            opened = tb.c.rows("MSM_MACHINE_CALIB_JUDGE_GET_001", {"machineId": mid})
            if not opened:
                return {"machineId": mid, "machineName": machine.get("machineName"), "rule": "R3",
                        "reason": "Đang hiệu chuẩn nhưng không có dòng chu kỳ mở", "days_late": 0,
                        "pic": tb._name(machine.get("pic")) if machine.get("pic") else "",
                        "next_step": "Kiểm tra dữ liệu chu kỳ"}
            due = rules.to_date(machine.get("nextCalibration"))
            due_date = dt.date.fromisoformat(due) if due else None
            pic = tb._name(machine.get("pic")) if machine.get("pic") else ""
            common = {"machineId": mid, "machineName": machine.get("machineName"), "pic": pic}
            if not opened[0].get("calibrationUnit") and due_date and due_date < today:
                history = tb.c.rows("MSM_MACHINE_CALIB_JUDGE_GET_002", {"machineId": mid})
                latest = max(history, key=lambda r: int(float(r.get("calibrationDate") or 0)), default={})
                if latest.get("effective") == "N":
                    days = (today - due_date).days
                    return {**common, "rule": "R2", "days_late": days,
                            "reason": f"Phán định Không đạt, quá ngày hẹn hiệu chuẩn lại {days} ngày",
                            "next_step": "Hiệu chuẩn lại"}
            if due_date and due_date < today:
                days = (today - due_date).days
                stage = _stage(opened[0])
                return {**common, "rule": "R1", "days_late": days,
                        "reason": f"Đang hiệu chuẩn nhưng đã quá hạn {days} ngày",
                        "next_step": _calib_step(stage, overdue=True)}
            return None
        except MsmApiError as e:
            log("stuck.error", machine=mid, error=str(e)[:160])
            return None

    active = [m for m in machines if m.get("calibrationStatus") == "In progress"]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        items = [item for item in pool.map(inspect, active) if item]

    for row in tb.c.rows("MSA_JUDGE_GET_001", {"year__eq": today.year}):
        machine = by_id.get(row.get("machineId"), {})
        plan = actions.parse_periods(row.get("planDateUnix"))
        result = actions.parse_periods(row.get("resultDateUnix"))
        for period, stamp in plan.items():
            plan_date = dt.datetime.fromtimestamp(stamp, rules.TZ).date()
            if plan_date >= today or period in result:
                continue
            days = (today - plan_date).days
            mid = row.get("machineId")
            items.append({"machineId": mid, "machineName": row.get("machineName") or machine.get("machineName"),
                          "rule": "R4", "reason": f"Kỳ MSA {period} năm {row.get('year')} quá kế hoạch {days} ngày, chưa có kết quả",
                          "days_late": days,
                          "pic": tb._name(machine.get("pic")) if machine.get("pic") else "",
                          "next_step": f"Nhập kết quả MSA kỳ {period}"})
    return sorted(items, key=lambda item: (-item["days_late"], item["machineId"] or ""))
