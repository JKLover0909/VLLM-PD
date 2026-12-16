"""Macro-action ghi ("tay chân" của Agent).

Mỗi macro = validate (đúng quy tắc của frontend) → kế hoạch các API call → chờ NGƯỜI xác nhận
→ thực thi đúng thứ tự frontend → ĐỌC LẠI để kiểm chứng (API trả 200 kể cả khi 0 dòng).

Thứ tự gọi API port từ mã frontend thật (reference/msm/frontend-src/build):
  - Thêm máy        : msm-machine-detail.js:_handleSave        (ADD_001 → CALIB_JUDGE_ADD_003)
  - Nhập hiệu chuẩn : msm-machine-calibration.js:378-417        (UPDATE_002 'In progress' → CALIB_JUDGE_UPDATE_001)
  - Phán định       : msm-machine-calibration.js:294-376        (CALIB_JUDGE_UPDATE_002 → ADD_003 → UPDATE_002)
  - Đổi trạng thái  : msm-machine-list.js:778-1010              (UPDATE_STATUS_001 → CALIB_JUDGE_DELETE_001)
  - Lưu trữ/khôi phục: msm-machine-list.js:~846 / archive:377   (UPDATE_ARCHIVE_STATUS_001)
"""
from __future__ import annotations

import datetime as dt
import functools
import inspect
from dataclasses import dataclass, field
from typing import Callable

from agent_core.safety.fingerprint import compute_fingerprint
from agent_core.safety.gate import ActionStep as Step
from agent_core.safety.gate import PendingAction as CorePendingAction
from agent_core.safety.gate import expires_at, new_id

from . import rules
from .client import MsmClient
from .trace import log


class ValidationError(ValueError):
    def __init__(self, msg: str, field: str | None = None):
        super().__init__(msg)
        self.field = field


@dataclass
class PendingAction(CorePendingAction):
    # Keep id and clock generation patchable/tied to the domain clock as before.
    id: str = field(default_factory=lambda: new_id())
    created: str = field(default_factory=lambda: rules.now().isoformat(timespec="seconds"))

    def preview(self) -> dict:
        attachment_keys = frozenset({"calib_attachment", "record_sheet", "judge_attachment"})
        params = {k: v for k, v in self.params.items() if k not in attachment_keys}
        if self.kind == "record_calibration" and params.get("applied_standard") is None:
            for step in self.steps:
                if isinstance(step.payload, dict) and "appliedStandard" in step.payload:
                    params["applied_standard"] = step.payload["appliedStandard"]
                    break
        params["has_attachment"] = any(self.params.get(k) for k in attachment_keys)
        return {"action_id": self.id, "kind": self.kind, "machineId": self.machine_id,
                "summary": self.summary,
                "api_chain": [f"{s.verb.upper()} {s.api} — {s.why}" for s in self.steps],
                "params": params,
                "expires_at": expires_at(self.created),
                "status": "CHỜ NGƯỜI DÙNG XÁC NHẬN (agent chưa ghi gì)"}


def to_dict(pa: PendingAction) -> dict:
    return {"action_id": pa.id, "planner": pa.planner, "params": pa.params, "kind": pa.kind,
            "machine_id": pa.machine_id, "summary": pa.summary, "created": pa.created,
            "expires_at": expires_at(pa.created),
            "note_suffix": pa.note_suffix,
            "steps": [{"api": s.api, "verb": s.verb, "payload": s.payload, "why": s.why} for s in pa.steps],
            "preview": pa.preview()}


def from_dict(d: dict) -> PendingAction:
    """Dựng lại thao tác chờ từ state; verify mới có sau khi soạn lại lúc xác nhận."""
    return PendingAction(d["kind"], d["machine_id"], d["summary"],
                         [Step(s["api"], s["verb"], s["payload"], s["why"]) for s in d["steps"]],
                         None, planner=d.get("planner", ""), params=d.get("params", {}),
                         note_suffix=d.get("note_suffix", ""), id=d["action_id"], created=d["created"])


def _planner(fn):
    sig = inspect.signature(fn)

    @functools.wraps(fn)
    def wrapper(c: MsmClient, *args, **kwargs):
        bound = sig.bind(c, *args, **kwargs)
        bound.apply_defaults()
        pa = fn(c, *args, **kwargs)
        pa.planner = fn.__name__
        pa.params = {k: v for k, v in bound.arguments.items() if k != "c"}
        return pa

    return wrapper


# ------------------------------------------------------------------ helpers
def _machine(c: MsmClient, machine_id: str) -> dict | None:
    rows = c.rows("MSM_MACHINE_GET_001", {"machineId__eq": machine_id})
    return rows[0] if rows else None


def _open_row(c: MsmClient, machine_id: str) -> dict | None:
    rows = c.rows("MSM_MACHINE_CALIB_JUDGE_GET_001", {"machineId": machine_id})
    return rows[0] if rows else None


def _is_calibrated(row: dict | None) -> bool:      # msm-machine-calibration.js:_checkIsCalibrated
    return bool(row) and bool(row.get("calibrationUnit")) and row.get("calibrationDate") not in (None, 0, "0", "")


def _sheet_flag(existing: str | None, has_file: bool) -> str:   # cờ "dính" như FE
    return "Y" if existing == "Y" or has_file else "N"


def _require(cond: bool, msg: str, field: str | None = None):
    if not cond:
        raise ValidationError(msg, field)


# ------------------------------------------------------------------ macro: thêm thiết bị
REQUIRED_NEW = ("machineId", "machineName", "model", "serialNumber", "pic", "projectName", "departmentId",
                "spec", "precision", "maker", "appliedStandard")


@_planner
def plan_create_machine(c: MsmClient, m: dict) -> PendingAction:
    m.update({k: (v.strip() if isinstance(v, str) else v) for k, v in m.items()})
    missing = [k for k in REQUIRED_NEW if not m.get(k)]
    snake = lambda k: "".join("_" + ch.lower() if ch.isupper() else ch for ch in k)
    _require(not missing, f"Thiếu trường bắt buộc: {', '.join(snake(k) for k in missing)}", snake(missing[0]) if missing else None)
    ids = {r.get("machineId") for r in c.rows("MSM_MACHINE_GET_ALL_MACHINE_ID_001")}
    _require(m["machineId"] not in ids, f"Mã máy {m['machineId']} đã tồn tại (MSM hoặc MSA)", "machine_id")

    from .tools import lookup
    from .toolbox import Toolbox
    tb = Toolbox(c)
    resolved_dept = lookup.resolve_department(tb, m["departmentId"])
    _require(resolved_dept is not None, f"Mã/bộ phận '{m['departmentId']}' không hợp lệ hoặc không có trong danh mục", "department_id")
    m["departmentId"] = resolved_dept

    norm_pic = lookup.normalize_pic(tb, m["pic"])
    _require(norm_pic is not None, f"Người phụ trách '{m['pic']}' không tồn tại trong hệ thống", "pic")
    m["pic"] = norm_pic

    need = (m.get("needCalibration") or ("Y" if m.get("nextCalibration") else "N")).upper()
    status = m.get("status") or "Active"
    body = {k: m.get(k, "") for k in REQUIRED_NEW}
    body.update(status=status, calibrator=m.get("calibrator", ""), purpose=m.get("purpose", ""),
                note=m.get("note", ""), isMsa="N", imgUrl="", machineAttachment="",
                calibrateSheet="N", abnormalSheet="N", lastCalibration=None,
                registeredDate=int(rules.now().timestamp()))
    steps = []
    if status == "Active" and need == "Y":
        _require(m.get("nextCalibration") and m.get("inspectCycle"),
                 "Máy cần hiệu chuẩn → bắt buộc next_calibration (YYYY-MM-DD) và inspect_cycle (số tháng)", "next_calibration")
        cycle = int(m["inspectCycle"])
        _require(cycle > 0, "Inspect cycle phải > 0", "inspect_cycle")
        nc = rules.parse_date(m["nextCalibration"])
        yesterday = int((rules.now() - dt.timedelta(days=1)).timestamp())
        _require(nc < rules.add_months(yesterday, cycle),
                 "Next calibration phải nhỏ hơn hôm qua + inspect cycle tháng (rule FE)", "next_calibration")
        body.update(nextCalibration=nc, inspectCycle=cycle, calibrationStatus="Not due yet")
        steps = [Step("MSM_MACHINE_ADD_001", "insert", body, "tạo thiết bị"),
                 Step("MSM_MACHINE_CALIB_JUDGE_ADD_003", "insert",
                      {"machineId": m["machineId"], "nextCalibrationHistory": nc}, "sinh dòng chu kỳ mở")]
    else:
        body.update(nextCalibration=None, inspectCycle=None, calibrationStatus="No need calibration")
        steps = [Step("MSM_MACHINE_ADD_001", "insert", body, "tạo thiết bị (không cần hiệu chuẩn)")]

    def verify(cc: MsmClient) -> dict:
        mm = _machine(cc, m["machineId"])
        op = _open_row(cc, m["machineId"]) if len(steps) > 1 else None
        ok = bool(mm) and (len(steps) == 1 or bool(op))
        return {"ok": ok, "machine": rules.machine_view(mm) if mm else None,
                "openRow": rules.calib_view(op) if op else None}

    return PendingAction("create_machine", m["machineId"],
                         f"Tạo thiết bị {m['machineId']} — {m['machineName']} ({status}, cần HC={need})",
                         steps, verify)


# ------------------------------------------------------------------ macro: nhập kết quả hiệu chuẩn
@_planner
def plan_record_calibration(c: MsmClient, machine_id: str, calibration_unit: str, calibration_date: str,
                            next_due_date: str | None = None, note: str = "",
                            calib_attachment: str = "", record_sheet: str = "",
                            applied_standard: str | None = None) -> PendingAction:
    m = _machine(c, machine_id)
    _require(m is not None, f"Không tìm thấy thiết bị {machine_id}", "machine_id")
    _require(m.get("status") == "Active" and m.get("nextCalibration"),
             "Machine is not active or next calibration is not set", "machine_id")
    op = _open_row(c, machine_id)
    _require(op is not None, "Thiết bị không có dòng chu kỳ mở (MSM_CALIB_JUDGE)", "machine_id")
    std = (applied_standard if applied_standard is not None else (m.get("appliedStandard") or "")).strip()
    _require(std, "Thiếu tiêu chuẩn áp dụng (Standard)", field="applied_standard")
    due = int(float(m["nextCalibration"]))
    cal = rules.parse_date(calibration_date)
    nxt = rules.parse_date(next_due_date) if next_due_date else rules.add_months(cal, int(m.get("inspectCycle") or 12))
    _require(calibration_unit.strip(), "Thiếu đơn vị hiệu chuẩn", "calibration_unit")
    _require(nxt > due, f"Next due date ({rules.to_date(nxt)}) phải lớn hơn due date ({rules.to_date(due)})", "next_due_date")
    warn = []
    if dt.datetime.fromtimestamp(cal, rules.TZ).month != dt.datetime.fromtimestamp(due, rules.TZ).month:
        warn.append("Tháng hiệu chuẩn khác tháng đến hạn (FE chỉ cảnh báo, không chặn)")
    machine_body = {"machineId": machine_id, "lastCalibration": int(rules.now().timestamp()),
                    "appliedStandard": std, "nextCalibration": due,
                    "nextDueDate": nxt, "calibrationStatus": "In progress",
                    "abnormalSheet": m.get("abnormalSheet") or "N",
                    "calibrateSheet": _sheet_flag(m.get("calibrateSheet"), bool(record_sheet))}
    calib_body = {"machineId": machine_id, "calibrationUnit": calibration_unit, "calibrationDate": cal,
                  "managerId": c.username, "calibAttachment": calib_attachment,
                  "calibRecordSheet": record_sheet, "noteCalib": note}
    steps = [Step("MSM_MACHINE_UPDATE_002", "update", machine_body, "máy → In progress"),
             Step("MSM_MACHINE_CALIB_JUDGE_UPDATE_001", "update", calib_body, "ghi kết quả hiệu chuẩn vào dòng mở")]

    def verify(cc: MsmClient) -> dict:
        mm, o = _machine(cc, machine_id), _open_row(cc, machine_id)
        ok = bool(mm) and mm.get("calibrationStatus") == "In progress" and _is_calibrated(o) \
            and int(float(o.get("calibrationDate"))) == cal
        return {"ok": ok, "machineStatus": mm.get("calibrationStatus") if mm else None,
                "openRow": rules.calib_view(o) if o else None}

    pa = PendingAction("record_calibration", machine_id,
                       f"Nhập hiệu chuẩn {machine_id}: đơn vị {calibration_unit}, ngày {rules.to_date(cal)}, "
                       f"hạn kế tiếp dự kiến {rules.to_date(nxt)}", steps, verify)
    pa.summary += (" | Cảnh báo: " + "; ".join(warn)) if warn else ""
    return pa


# ------------------------------------------------------------------ macro: phán định
@_planner
def plan_judge(c: MsmClient, machine_id: str, effective: str, official: bool = True,
               reschedule_date: str | None = None, note: str = "", judge_attachment: str = "") -> PendingAction:
    effective = effective.upper()
    _require(effective in ("Y", "N"), "effective phải là Y (Đạt) hoặc N (Không đạt)", "effective")
    m = _machine(c, machine_id)
    _require(m is not None, f"Không tìm thấy thiết bị {machine_id}")
    _require(m.get("status") == "Active", "Thiết bị không Active")
    op = _open_row(c, machine_id)
    _require(_is_calibrated(op), "Machine is not calibrated — phải nhập hiệu chuẩn trước khi phán định")
    due = int(float(m["nextCalibration"]))
    nxt = int(float(m.get("nextDueDate") or 0)) or None
    resched = None
    if effective == "N":
        _require(reschedule_date, "Không đạt → bắt buộc ngày hẹn hiệu chuẩn lại (reschedule date)", "reschedule_date")
        resched = rules.parse_date(reschedule_date)
        _require(resched > due, "Reschedule date phải lớn hơn due date", "reschedule_date")
        _require(resched > int(rules.now().timestamp()), "Reschedule date phải ở tương lai", "reschedule_date")
    if effective == "Y" and official:
        _require(nxt, "Thiếu next due date (chưa nhập hiệu chuẩn đúng quy trình?)")
    judge_body = {"machineId": machine_id, "effective": effective, "rescheduleDate": resched,
                  "approverId": c.username, "noteJudge": note, "judgeAttachment": judge_attachment,
                  "isDraft": "N" if official else "Y",
                  "calibrationUnit": op.get("calibrationUnit"), "calibrationDate": op.get("calibrationDate"),
                  "managerId": op.get("managerId"), "calibAttachment": op.get("calibAttachment") or "",
                  "calibRecordSheet": op.get("calibRecordSheet") or "", "noteCalib": op.get("noteCalib") or "",
                  "nextCalibrationHistory": op.get("nextCalibrationHistory")}
    base_m = {"machineId": machine_id, "lastCalibration": int(rules.now().timestamp()),
              "appliedStandard": m.get("appliedStandard") or "",
              "abnormalSheet": m.get("abnormalSheet") or "N", "calibrateSheet": m.get("calibrateSheet") or "N"}
    steps = [Step("MSM_MACHINE_CALIB_JUDGE_UPDATE_002", "update", judge_body,
                  "lưu phán định " + ("chính thức" if official else "nháp"))]
    if not official:
        steps.insert(0, Step("MSM_MACHINE_UPDATE_002", "update",
                             {**base_m, "nextCalibration": due, "nextDueDate": nxt,
                              "calibrationStatus": "In progress"}, "máy giữ In progress"))
    elif effective == "Y":
        steps += [Step("MSM_MACHINE_CALIB_JUDGE_ADD_003", "insert",
                       {"machineId": machine_id, "nextCalibrationHistory": nxt}, "sinh chu kỳ mới"),
                  Step("MSM_MACHINE_UPDATE_002", "update",
                       {**base_m, "nextCalibration": nxt, "nextDueDate": None,
                        "calibrationStatus": "Not due yet"}, "máy → Not due yet, hạn mới")]
    else:
        steps += [Step("MSM_MACHINE_CALIB_JUDGE_ADD_003", "insert",
                       {"machineId": machine_id, "nextCalibrationHistory": resched}, "sinh dòng hẹn lại"),
                  Step("MSM_MACHINE_UPDATE_002", "update",
                       {**base_m, "nextCalibration": resched, "nextDueDate": nxt,
                        "calibrationStatus": "In progress"}, "máy giữ In progress tới ngày hẹn")]

    def verify(cc: MsmClient) -> dict:
        mm = _machine(cc, machine_id)
        hist = cc.rows("MSM_MACHINE_CALIB_JUDGE_GET_002", {"machineId": machine_id})
        if not official:
            o = _open_row(cc, machine_id)
            ok = bool(o) and o.get("isDraft") == "Y"
        elif effective == "Y":
            ok = bool(mm) and mm.get("calibrationStatus") == "Not due yet" and int(float(mm["nextCalibration"])) == nxt
        else:
            ok = bool(mm) and int(float(mm["nextCalibration"])) == resched
        return {"ok": ok, "machine": rules.machine_view(mm) if mm else None, "historyRows": len(hist)}

    label = {"Y": "ĐẠT", "N": "KHÔNG ĐẠT"}[effective]
    s = f"Phán định {label} ({'chính thức' if official else 'lưu nháp'}) cho {machine_id}"
    if official and effective == "Y":
        s += f" → hạn hiệu chuẩn mới {rules.to_date(nxt)}"
    if resched:
        s += f" → hẹn lại {rules.to_date(resched)}"
    return PendingAction("judge", machine_id, s, steps, verify)


# ------------------------------------------------------------------ macro: trạng thái / lưu trữ
@_planner
def plan_change_status(c: MsmClient, machine_id: str, status: str) -> PendingAction:
    _require(status in ("Scrap", "Broken", "Unused"), "status phải là Scrap / Broken / Unused", "status")
    m = _machine(c, machine_id)
    _require(m is not None, f"Không tìm thấy thiết bị {machine_id}")
    steps = [Step("MSM_MACHINE_UPDATE_STATUS_001", "update",
                  {"machineId": machine_id, "status": status, "calibrationStatus": "No need calibration",
                   "nextCalibration": None, "inspectCycle": None}, f"máy → {status}"),
             Step("MSM_MACHINE_CALIB_JUDGE_DELETE_001", "delete", {"machineId": machine_id},
                  "xóa dòng chu kỳ mở (như FE)")]

    def verify(cc):
        mm = _machine(cc, machine_id)
        return {"ok": bool(mm) and mm.get("status") == status, "machine": rules.machine_view(mm) if mm else None}

    return PendingAction("change_status", machine_id,
                         f"Chuyển {machine_id} sang {status} (dừng theo dõi hiệu chuẩn, xóa chu kỳ mở)", steps, verify)


@_planner
def plan_archive(c: MsmClient, machine_id: str, archive: bool = True) -> PendingAction:
    api = "MSM_MACHINE_ARCHIVE_GET_001" if not archive else "MSM_MACHINE_GET_001"
    rows = c.rows(api, {"machineId__eq": machine_id})
    _require(bool(rows), f"Không tìm thấy {machine_id} trong danh sách {'đang theo dõi' if archive else 'lưu trữ'}")
    flag = "Y" if archive else "N"
    steps = [Step("MSM_MACHINE_UPDATE_ARCHIVE_STATUS_001", "update", {"machineId": machine_id, "isArchive": flag},
                  "lưu trữ" if archive else "khôi phục")]

    def verify(cc):
        back = cc.rows("MSM_MACHINE_ARCHIVE_GET_001" if archive else "MSM_MACHINE_GET_001",
                       {"machineId__eq": machine_id})
        return {"ok": bool(back)}

    return PendingAction("archive" if archive else "restore", machine_id,
                         f"{'Lưu trữ' if archive else 'Khôi phục'} thiết bị {machine_id}", steps, verify)


# ------------------------------------------------------------------ macro: sửa thông tin thiết bị đo
UPDATE_KEYS = ("id", "machineId", "machineName", "model", "serialNumber", "pic", "departmentId", "calibrator",
               "lastCalibration", "nextCalibration", "calibrationStatus", "inspectCycle", "spec", "precision",
               "maker", "calibrateSheet", "abnormalSheet", "appliedStandard", "note", "status", "purpose",
               "isMsa", "imgUrl", "machineAttachment", "projectName")
FORBIDDEN_UPDATE_KEYS = frozenset({
    "id", "machineId", "status", "calibrationStatus", "lastCalibration", "nextCalibration",
    "isMsa", "imgUrl", "machineAttachment", "calibrateSheet", "abnormalSheet",
})
UPDATE_TEXT_FIELDS = {
    "machine_name": ("machineName", "tên máy"),
    "model": ("model", "model"),
    "serial_number": ("serialNumber", "số serial"),
    "maker": ("maker", "hãng sản xuất"),
    "spec": ("spec", "thông số"),
    "precision": ("precision", "độ chính xác"),
    "applied_standard": ("appliedStandard", "tiêu chuẩn áp dụng"),
    "note": ("note", "ghi chú"),
    "purpose": ("purpose", "mục đích"),
    "project_name": ("projectName", "dự án"),
}
SELF_WORDS = frozenset({"tôi", "mình", "me", "em"})


@_planner
def plan_update_machine(c: MsmClient, machine_id: str,
                        pic: str | None = None, add_pic: str | None = None,
                        calibrator: str | None = None,
                        machine_name: str | None = None,
                        model: str | None = None,
                        serial_number: str | None = None,
                        department_id: str | None = None,
                        maker: str | None = None,
                        spec: str | None = None,
                        precision: str | None = None,
                        applied_standard: str | None = None,
                        note: str | None = None,
                        purpose: str | None = None,
                        project_name: str | None = None,
                        inspect_cycle: int | None = None) -> PendingAction:
    """msm-machine-detail.js:176-181 (MSM_MACHINE_UPDATE_001 PUT, SQL ... WHERE ID=:ID): sửa thông tin thiết bị."""
    if machine_name is not None and not str(machine_name).strip():
        _require(False, "Tên thiết bị không được để trống", "machine_name")

    pic, add_pic, calibrator = (None if v is None or str(v).strip() == "" else v
                                for v in (pic, add_pic, calibrator))
    cleaned_texts = {
        k: None if v is None or str(v).strip() == "" else str(v).strip()
        for k, v in [
            ("machine_name", machine_name),
            ("model", model),
            ("serial_number", serial_number),
            ("maker", maker),
            ("spec", spec),
            ("precision", precision),
            ("applied_standard", applied_standard),
            ("note", note),
            ("purpose", purpose),
            ("project_name", project_name),
        ]
    }
    dep_cleaned = None if department_id is None or str(department_id).strip() == "" else str(department_id).strip()
    cycle_cleaned = None if inspect_cycle is None else inspect_cycle

    all_inputs = [pic, add_pic, calibrator, dep_cleaned, cycle_cleaned] + list(cleaned_texts.values())
    _require(any(v is not None for v in all_inputs), "Cần ít nhất một trường cần sửa")

    m = _machine(c, machine_id)
    _require(m is not None, f"Không tìm thấy thiết bị {machine_id}", "machine_id")
    _require(m.get("id") not in (None, ""), "Không đọc được ID dòng máy", "machine_id")

    from .tools import lookup
    from .toolbox import Toolbox
    tb = Toolbox(c)

    def person(x, field):
        x = str(x).strip()
        if x.casefold() in SELF_WORDS:
            return c.username
        n = lookup.normalize_pic(tb, x)
        _require(n is not None, f"Người phụ trách '{x}' không tồn tại trong hệ thống", field)
        return n

    new = {}
    if pic is not None:
        new["pic"] = ",".join(person(p, "pic") for p in str(pic).split(",") if p.strip())
    if add_pic is not None:
        cur = [p.strip() for p in str(m.get("pic") or "").split(",") if p.strip()]
        p = person(add_pic, "add_pic")
        new["pic"] = ",".join(cur + ([p] if p not in cur else []))
    if calibrator is not None:
        x = str(calibrator).strip()
        _require(x, "Thiếu người/đơn vị hiệu chuẩn", "calibrator")
        new["calibrator"] = c.username if x.casefold() in SELF_WORDS else (lookup.normalize_pic(tb, x) or x)

    for arg_name, (db_key, _) in UPDATE_TEXT_FIELDS.items():
        if cleaned_texts[arg_name] is not None:
            new[db_key] = cleaned_texts[arg_name]

    if dep_cleaned is not None:
        resolved_dep = lookup.resolve_department(tb, dep_cleaned)
        _require(resolved_dep is not None, f"Bộ phận '{dep_cleaned}' không tồn tại trong hệ thống", "department_id")
        new["departmentId"] = resolved_dep

    if cycle_cleaned is not None:
        try:
            c_val = int(cycle_cleaned)
        except (ValueError, TypeError):
            _require(False, "Chu kỳ kiểm tra phải là số nguyên", "inspect_cycle")
        _require(c_val > 0, "Chu kỳ kiểm tra phải lớn hơn 0", "inspect_cycle")
        new["inspectCycle"] = c_val

    changed = {}
    for k, v in new.items():
        cur_v = m.get(k)
        if k == "inspectCycle":
            try:
                cur_int = int(cur_v) if cur_v is not None else None
            except (ValueError, TypeError):
                cur_int = None
            if cur_int != v:
                changed[k] = v
        else:
            if (cur_v or "") != v:
                changed[k] = v

    _require(changed, "Không có gì thay đổi")

    body = {k: m.get(k) for k in UPDATE_KEYS}
    body.update(changed)
    parts = []
    if "pic" in changed:
        parts.append(f"PIC {m.get('pic') or '(trống)'} → {changed['pic']}")
    if "calibrator" in changed:
        parts.append(f"người hiệu chuẩn {m.get('calibrator') or '(trống)'} → {changed['calibrator']}")
    if "departmentId" in changed:
        parts.append(f"bộ phận {m.get('departmentId') or '(trống)'} → {changed['departmentId']}")
    if "inspectCycle" in changed:
        parts.append(f"chu kỳ kiểm tra {m.get('inspectCycle') or '(trống)'} → {changed['inspectCycle']} tháng")
    for _, (db_key, label) in UPDATE_TEXT_FIELDS.items():
        if db_key in changed:
            parts.append(f"{label} {m.get(db_key) or '(trống)'} → {changed[db_key]}")

    summary = f"Sửa máy {machine_id}: " + "; ".join(parts)
    if "calibrator" in changed:
        summary += " (người hiệu chuẩn không hiển thị trên web MSM)"
    steps = [Step("MSM_MACHINE_UPDATE_001", "update", body, "sửa thông tin thiết bị")]

    def verify(cc):
        mm = _machine(cc, machine_id)
        if not mm:
            return {"ok": False, "machine": None}
        ok = True
        for k, v in changed.items():
            if k == "inspectCycle":
                try:
                    if int(mm.get(k) or 0) != v:
                        ok = False
                        break
                except (ValueError, TypeError):
                    ok = False
                    break
            else:
                if (mm.get(k) or "") != v:
                    ok = False
                    break
        return {"ok": ok, "machine": rules.machine_view(mm) if mm else None}

    return PendingAction("update_machine", machine_id, summary, steps, verify)


# ------------------------------------------------------------------ executor
def execute(c: MsmClient, pa: PendingAction) -> dict:
    done = []
    for i, s in enumerate(pa.steps, 1):
        try:
            body = c.write(s.api, s.payload, s.verb)
            done.append({"step": i, "api": s.api, "ok": True, "requestId": body.get("requestId"),
                         "why": s.why})
        except Exception as e:                                   # dừng ngay, báo bước hỏng
            done.append({"step": i, "api": s.api, "ok": False, "error": str(e)[:200], "why": s.why})
            log("action.failed", id=pa.id, kind=pa.kind, step=i, error=str(e)[:200])
            return {"ok": False, "failed_step": i, "steps": done,
                    "note": "Chuỗi không transaction — các bước trước đã ghi; cần kiểm tra/khôi phục thủ công"}
    try:
        v = pa.verify(c)
    except Exception as e:                                      # đã ghi rồi — không được ném sau đó
        log("action.verify_failed", id=pa.id, kind=pa.kind, error=str(e)[:200])
        return {"ok": False, "steps": done, "written": True,
                "verification": {"ok": False, "error": "VERIFY_FAILED", "message": str(e)[:200]}}
    log("action.done", id=pa.id, kind=pa.kind, machine=pa.machine_id, verified=v.get("ok"))
    return {"ok": bool(v.get("ok")), "steps": done, "verification": v}


# ------------------------------------------------------------------ macro: kích hoạt lại máy
@_planner
def plan_activate(c: MsmClient, machine_id: str, need_calibration: str = "Y",
                  next_calibration: str | None = None, inspect_cycle: int | None = None) -> PendingAction:
    """msm-machine-list.js:_handleActiveMachine (667-740): UPDATE_STATUS_001 → (ADD_003 nếu cần HC)."""
    m = _machine(c, machine_id)
    _require(m is not None, f"Không tìm thấy thiết bị {machine_id} trong danh sách đang theo dõi", "machine_id")
    _require(m.get("status") != "Active", f"{machine_id} đã Active")
    need = (need_calibration or "Y").upper()
    if need == "Y":
        _require(next_calibration and inspect_cycle,
                 "Cần hiệu chuẩn → bắt buộc next_calibration (YYYY-MM-DD) và inspect_cycle (số tháng)", "next_calibration")
        cycle = int(inspect_cycle)
        _require(cycle > 0, "inspect_cycle phải > 0", "inspect_cycle")
        nc = rules.parse_date(next_calibration)
        yesterday = int((rules.now() - dt.timedelta(days=1)).timestamp())
        _require(nc < rules.add_months(yesterday, cycle),
                 "next_calibration phải nhỏ hơn hôm qua + inspect_cycle tháng (rule FE)", "next_calibration")
        steps = [Step("MSM_MACHINE_UPDATE_STATUS_001", "update",
                      {"machineId": machine_id, "status": "Active", "calibrationStatus": "Not due yet",
                       "nextCalibration": nc, "inspectCycle": cycle}, "máy → Active, Not due yet"),
                 Step("MSM_MACHINE_CALIB_JUDGE_ADD_003", "insert",
                      {"machineId": machine_id, "nextCalibrationHistory": nc}, "sinh dòng chu kỳ mở")]
    else:
        steps = [Step("MSM_MACHINE_UPDATE_STATUS_001", "update",
                      {"machineId": machine_id, "status": "Active", "calibrationStatus": "No need calibration",
                       "nextCalibration": None, "inspectCycle": None}, "máy → Active (không cần HC)")]

    def verify(cc):
        mm = _machine(cc, machine_id)
        ok = bool(mm) and mm.get("status") == "Active" and (need == "N" or _open_row(cc, machine_id) is not None)
        return {"ok": ok, "machine": rules.machine_view(mm) if mm else None}

    return PendingAction("activate", machine_id, f"Kích hoạt lại {machine_id} (cần HC={need}"
                         + (f", hạn {next_calibration}, chu kỳ {inspect_cycle} tháng)" if need == "Y" else ")"),
                         steps, verify)


# ------------------------------------------------------------------ macro: MSA — kế hoạch / kết quả 1 kỳ
def parse_periods(s: str | None) -> dict[int, int]:
    """'1:1765213200,2:1798131600' → {1: ..., 2: ...} (msa-plan-detail.js:_parseUnixKeyedList)."""
    out: dict[int, int] = {}
    for i, part in enumerate([p for p in str(s or "").split(",") if p.strip()], 1):
        if ":" in part:
            k, v = part.split(":", 1)
            out[int(k)] = int(float(v))
        else:                                    # định dạng cũ: danh sách số không có khoá
            out[i] = int(float(part))
    return out


def format_periods(m: dict[int, int]) -> str:
    return ",".join(f"{k}:{m[k]}" for k in sorted(m))


@_planner
def plan_msa_period(c: MsmClient, machine_id: str, year: int, period: int, plan_date: str | None = None,
                    result_date: str | None = None, conclusion: str | None = None,
                    is_judge_ok: str | None = None) -> PendingAction:
    """Ghi ngày kế hoạch/kết quả của 1 kỳ MSA (MSA_JUDGE_UPDATE_001), giữ nguyên các kỳ khác.
    Quy tắc port từ msa-plan-detail.js: kỳ k chỉ sửa khi kỳ k-1 có cả plan & result (:456);
    result cần plan cùng kỳ (:367-374); ngày tăng dần theo kỳ (:212-246); số kỳ = floor(12/periodic)."""
    year, period = int(year), int(period)
    rows = c.rows("MSA_JUDGE_GET_001", {"machineId__eq": machine_id, "year__eq": year})
    _require(bool(rows), f"Không có kế hoạch MSA năm {year} cho {machine_id}")
    r = rows[0]
    cfg = c.rows("MSA_MACHINE_GET_CURRENT_PERIODIC_001", {"machineId": machine_id, "year": year})
    periodic = int((cfg[0].get("periodic") if cfg else None) or 12)
    n = max(1, 12 // periodic)
    _require(1 <= period <= n, f"Năm {year} máy {machine_id} chỉ có {n} kỳ (periodic={periodic} tháng)", "period")
    _require(plan_date or result_date or conclusion is not None or is_judge_ok,
             "Cần ít nhất một trong: plan_date, result_date, conclusion, is_judge_ok")
    plan, res = parse_periods(r.get("planDateUnix")), parse_periods(r.get("resultDateUnix"))
    if period > 1:
        _require(period - 1 in plan and period - 1 in res,
                 f"Kỳ {period - 1} chưa đủ ngày kế hoạch + kết quả → chưa được nhập kỳ {period}")
    if plan_date:
        plan[period] = rules.parse_date(plan_date)
    if result_date:
        _require(period in plan, f"Kỳ {period} chưa có ngày kế hoạch → không thể nhập kết quả")
        res[period] = rules.parse_date(result_date)
    for name, mp in (("kế hoạch", plan), ("kết quả", res)):
        ks = sorted(mp)
        for a, b in zip(ks, ks[1:]):
            _require(mp[a] < mp[b], f"Ngày {name} phải tăng dần theo kỳ (kỳ {a} ≥ kỳ {b})",
                     "plan_date" if name == "kế hoạch" and plan_date else "result_date" if name == "kết quả" and result_date else None)
    ok_flag = (is_judge_ok or r.get("isJudgeOk") or "").upper()
    _require(ok_flag in ("", "Y", "N"), "is_judge_ok phải là Y (OK) hoặc N (NG)", "is_judge_ok")
    for f in ("prdSample", "dataType", "object"):
        _require(r.get(f), f"Dòng MSA thiếu {f} — cần nhập trên web trước (rule FE)")
    body = {"machineId": machine_id, "year": year, "prdSample": r.get("prdSample"), "dataType": r.get("dataType"),
            "object": r.get("object"), "planDateUnix": format_periods(plan), "resultDateUnix": format_periods(res),
            "conclusion": r.get("conclusion") if conclusion is None else conclusion,
            "isJudgeOk": ok_flag, "gageRrAttachment": r.get("gageRrAttachment") or ""}
    steps = [Step("MSA_JUDGE_UPDATE_001", "update", body, f"ghi kỳ {period}/{n} (giữ nguyên các kỳ khác)")]

    def verify(cc):
        back = cc.rows("MSA_JUDGE_GET_001", {"machineId__eq": machine_id, "year__eq": year})
        b = back[0] if back else {}
        ok = parse_periods(b.get("planDateUnix")) == plan and parse_periods(b.get("resultDateUnix")) == res
        return {"ok": ok, "plan": {k: rules.to_date(v) for k, v in parse_periods(b.get("planDateUnix")).items()},
                "result": {k: rules.to_date(v) for k, v in parse_periods(b.get("resultDateUnix")).items()},
                "isJudgeOk": b.get("isJudgeOk")}

    parts = []
    if plan_date:
        parts.append(f"kế hoạch {rules.to_date(plan[period])}")
    if result_date:
        parts.append(f"kết quả {rules.to_date(res[period])}")
    if is_judge_ok:
        parts.append(f"phán định {'OK' if ok_flag == 'Y' else 'NG'}")
    if conclusion is not None:
        parts.append(f"kết luận '{conclusion}'")
    return PendingAction("msa_period", machine_id, f"MSA {machine_id} năm {year} kỳ {period}/{n}: " + ", ".join(parts),
                         steps, verify)


PLANNERS = {
    "plan_create_machine": plan_create_machine,
    "plan_record_calibration": plan_record_calibration,
    "plan_judge": plan_judge,
    "plan_change_status": plan_change_status,
    "plan_archive": plan_archive,
    "plan_update_machine": plan_update_machine,
    "plan_activate": plan_activate,
    "plan_msa_period": plan_msa_period,
}

VOLATILE_KEYS = frozenset({"lastCalibration", "registeredDate"})


def replan(c: MsmClient, pa: PendingAction) -> PendingAction:
    """Soạn lại thao tác từ (planner, params) trên dữ liệu mới nhất. Giữ id/created; summary là bản mới soạn."""
    fresh = PLANNERS[pa.planner](c, **pa.params)
    fresh.id, fresh.created = pa.id, pa.created
    fresh.note_suffix = pa.note_suffix
    fresh.summary += pa.note_suffix
    return fresh


def fingerprint(pa: PendingAction) -> list[tuple]:
    return compute_fingerprint(pa, VOLATILE_KEYS)
