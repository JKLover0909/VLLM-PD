"""Tool ghi: chỉ SOẠN PendingAction, runtime chờ người dùng xác nhận."""
from __future__ import annotations

import re

from .. import actions, forms, rules
from ..trace import log
from .read import read_uploaded_certificate
from .registry import tool

S = {"type": "string"}


@tool("propose_calibration_from_certificate", "SOẠN thao tác nhập kết quả hiệu chuẩn TRỰC TIẾP từ chứng chỉ người "
      "dùng vừa tải lên (tự đọc chứng chỉ, tự điền đơn vị/ngày/hạn, đính kèm file). Dùng khi người dùng nói "
      "'nhập theo chứng chỉ', 'cập nhật theo giấy hiệu chuẩn này'.",
      {"machine_id": {**S, "description": "nếu người dùng nêu; bỏ trống thì lấy mã trên chứng chỉ"}})
def propose_calibration_from_certificate(tb, machine_id=None):
    """Workflow tool: đọc chứng chỉ → soạn propose_record_calibration bằng số liệu trên chứng chỉ (deterministic).
    Lý do: chuỗi 2 tool (đọc → soạn) không ổn định với model 9B (đo: 1/2 lần dừng giữa chừng)."""
    info = read_uploaded_certificate(tb)
    if info.get("error"):
        return info
    certs = [c for c in info["certificates"] if c.get("fields")]
    if machine_id:
        certs = [c for c in certs if (c.get("matchedMachine") or c["fields"].get("machine_id") or "").lower()
                 == machine_id.lower()] or certs
    if not certs:
        return {"error": "VALIDATION", "message": "Không đọc được chứng chỉ nào có dữ liệu"}
    mid = machine_id or certs[0].get("matchedMachine") or certs[0]["fields"].get("machine_id")
    if len(certs) > 1:
        machines = tb.c.rows("MSM_MACHINE_GET_001", {"machineId__eq": mid}) if mid else []
        serial = (machines[0].get("serialNumber") or "").strip().casefold() if machines else ""
        if serial:
            matches = [c for c in certs if (c["fields"].get("serial") or "").strip().casefold() == serial]
            if matches:
                certs = matches
        if len(certs) > 1:
            return {"error": "VALIDATION", "message": f"Có {len(certs)} chứng chỉ cho {mid}: "
                    f"{', '.join(c.get('file') or '' for c in certs)} — hỏi người dùng chọn file nào"}
    c = certs[0]
    f = c["fields"]
    missing = [k for k in ("calibration_unit", "calibration_date") if not f.get(k)]
    if not mid or missing:
        return {"error": "VALIDATION", "message": "Chứng chỉ thiếu " + ", ".join(missing or ["mã máy"])
                + " — hỏi người dùng giá trị còn thiếu rồi gọi propose_record_calibration", "certificate": c}
    uploads = tb.uploads
    chosen = [u for u in uploads if u.get("name") == c.get("file")]
    try:
        tb.uploads = chosen
        out = propose_record_calibration(tb, mid, f["calibration_unit"], f["calibration_date"], f.get("next_due_date"))
    finally:
        tb.uploads = list(tb.uploads) + [u for u in uploads if u not in chosen]
    if isinstance(out, dict) and out.get("action_id"):
        out["certificate"] = {"no": f.get("certificate_no"), "result": f.get("result"),
                              "result_text": f.get("result_text"), "warnings": c.get("warnings")}
        out["after_confirm"] = ("Chứng chỉ ghi ĐẠT → có thể soạn propose_judge(effective='Y')" if f.get("result") == "PASS"
                                else "Chứng chỉ ghi KHÔNG ĐẠT → propose_judge(effective='N') cần ngày hẹn lại"
                                if f.get("result") == "FAIL" else None)
    return out


@tool("propose_record_calibration", "SOẠN thao tác nhập kết quả hiệu chuẩn cho 1 máy (chưa ghi). "
      "Ngày dạng YYYY-MM-DD. next_due_date mặc định = ngày hiệu chuẩn + chu kỳ.",
      {"machine_id": S, "calibration_unit": S, "calibration_date": S, "next_due_date": S, "note": S,
       "attach_uploaded_as": {**S, "enum": ["certificate", "record_sheet", "none"],
                              "description": "file người dùng vừa tải lên chat dùng làm chứng chỉ (mặc định) hay record sheet"}},
      ["machine_id", "calibration_unit", "calibration_date"])
def propose_record_calibration(tb, machine_id, calibration_unit, calibration_date, next_due_date=None, note="",
                               attach_uploaded_as="certificate", applied_standard=None, **kw):
    # Số liệu trên chứng chỉ đã đọc là nguồn sự thật → ghi đè giá trị LLM tự điền (đã đo: LLM lấy nhầm
    # tên hãng 'Mitutoyo' làm đơn vị hiệu chuẩn ở lượt hội thoại sau). Lệch được nêu rõ trên thẻ xác nhận.
    machines = tb.c.rows("MSM_MACHINE_GET_001", {"machineId__eq": machine_id})
    serial = machines[0].get("serialNumber") if machines else None
    cert, fixes = tb._cert_for(machine_id, serial=serial), []
    if cert and "_ambiguous" in cert:
        files = cert["_ambiguous"]
        return {"error": "VALIDATION", "message": f"Có {len(files)} chứng chỉ cho {machine_id}: "
                f"{', '.join(files)} — hỏi người dùng chọn file", "field": None}
    if cert:
        for arg, key in (("calibration_unit", "calibration_unit"), ("calibration_date", "calibration_date"),
                         ("next_due_date", "next_due_date")):
            cv, lv = cert.get(key), locals()[arg]
            if cv and cv != lv:
                if lv:
                    fixes.append(f"{arg}: '{lv}' → '{cv}' (theo chứng chỉ)")
                if arg == "calibration_unit":
                    calibration_unit = cv
                elif arg == "calibration_date":
                    calibration_date = cv
                else:
                    next_due_date = cv
        if cert.get("certificate_no") and cert["certificate_no"] not in (note or ""):
            note = ((note + " | ") if note else "") + f"Chứng chỉ số {cert['certificate_no']}"
        log("cert.override", machine=machine_id, fixes=fixes)

    def build():
        urls = tb._take_uploads() if attach_uploaded_as != "none" and tb.uploads else ""
        cert_urls = urls if attach_uploaded_as == "certificate" else ""
        sheet = urls if attach_uploaded_as == "record_sheet" else ""
        pa = actions.plan_record_calibration(tb.c, machine_id, calibration_unit, calibration_date,
                                             next_due_date, note, cert_urls, sheet,
                                             applied_standard=applied_standard)
        if fixes:
            suffix = " | Đã chỉnh theo chứng chỉ: " + "; ".join(fixes)
            pa.summary += suffix
            pa.note_suffix += suffix
        return tb._attach_note(pa, "chứng chỉ" if cert_urls else "record sheet", urls)
    return tb._propose(build)


@tool("propose_judge", "SOẠN thao tác phán định kết quả hiệu chuẩn (chưa ghi). effective Y=Đạt, N=Không đạt "
      "(cần reschedule_date). official=false để lưu nháp.",
      {"machine_id": S, "effective": {**S, "enum": ["Y", "N"]}, "official": {"type": "boolean"},
       "reschedule_date": S, "note": S,
       "attach_uploaded": {"type": "boolean", "description": "đính kèm file người dùng vừa tải lên làm biên bản phán định"}},
      ["machine_id", "effective"])
def propose_judge(tb, machine_id, effective, official=True, reschedule_date=None, note="", attach_uploaded=True):
    def build():
        urls = tb._take_uploads() if attach_uploaded and tb.uploads else ""
        pa = actions.plan_judge(tb.c, machine_id, effective, official, reschedule_date, note, urls)
        return tb._attach_note(pa, "biên bản phán định", urls)
    return tb._propose(build)


@tool("propose_create_machine", "SOẠN thao tác thêm thiết bị đo mới (chưa ghi). next_calibration YYYY-MM-DD.",
      {"machine_id": S, "machine_name": S, "model": S, "serial_number": S, "pic": S, "project_name": S,
       "department_id": S, "spec": S, "precision": S, "maker": S, "applied_standard": S,
       "need_calibration": {**S, "enum": ["Y", "N"]}, "next_calibration": S, "inspect_cycle": {"type": "integer"},
       "note": S},
      ["machine_id", "machine_name", "model", "serial_number", "pic", "project_name", "department_id",
       "spec", "precision", "maker", "applied_standard", "need_calibration", "next_calibration", "inspect_cycle"])
def propose_create_machine(tb, **kw):
    m = {"machineId": kw.get("machine_id"), "machineName": kw.get("machine_name"), "model": kw.get("model"),
         "serialNumber": kw.get("serial_number"), "pic": kw.get("pic"), "projectName": kw.get("project_name"),
         "departmentId": kw.get("department_id"), "spec": kw.get("spec"), "precision": kw.get("precision"),
         "maker": kw.get("maker"), "appliedStandard": kw.get("applied_standard"),
         "needCalibration": kw.get("need_calibration", "Y"), "nextCalibration": kw.get("next_calibration"),
         "inspectCycle": kw.get("inspect_cycle"), "note": kw.get("note", "")}
    return tb._propose(lambda: actions.plan_create_machine(tb.c, m))


@tool("propose_change_status", "SOẠN thao tác chuyển máy sang Scrap/Broken/Unused (chưa ghi).",
      {"machine_id": S, "status": {**S, "enum": ["Scrap", "Broken", "Unused"]}}, ["machine_id", "status"])
def propose_change_status(tb, machine_id, status):
    return tb._propose(lambda: actions.plan_change_status(tb.c, machine_id, status))


@tool("propose_activate", "SOẠN thao tác kích hoạt lại máy đang Scrap/Broken/Unused về Active (chưa ghi). "
      "need_calibration=Y thì bắt buộc next_calibration (YYYY-MM-DD) và inspect_cycle (tháng).",
      {"machine_id": S, "need_calibration": {**S, "enum": ["Y", "N"]}, "next_calibration": S,
       "inspect_cycle": {"type": "integer"}}, ["machine_id", "need_calibration"])
def propose_activate(tb, machine_id, need_calibration="Y", next_calibration=None, inspect_cycle=None):
    return tb._propose(lambda: actions.plan_activate(tb.c, machine_id, need_calibration,
                                                     next_calibration, inspect_cycle))


@tool("propose_msa_period", "SOẠN thao tác ghi MSA cho 1 kỳ (chưa ghi): ngày kế hoạch và/hoặc ngày kết quả, "
      "kết luận, phán định OK/NG. Ngày dạng YYYY-MM-DD.",
      {"machine_id": S, "year": {"type": "integer"}, "period": {"type": "integer", "description": "số kỳ, bắt đầu từ 1"},
       "plan_date": S, "result_date": S, "conclusion": S, "is_judge_ok": {**S, "enum": ["Y", "N"]}},
      ["machine_id", "year", "period"])
def propose_msa_period(tb, machine_id, year, period, plan_date=None, result_date=None,
                       conclusion=None, is_judge_ok=None):
    return tb._propose(lambda: actions.plan_msa_period(tb.c, machine_id, year, period, plan_date,
                                                       result_date, conclusion, is_judge_ok))


@tool("propose_archive", "SOẠN thao tác lưu trữ (archive=true) hoặc khôi phục (archive=false) máy (chưa ghi).",
      {"machine_id": S, "archive": {"type": "boolean"}}, ["machine_id"])
def propose_archive(tb, machine_id, archive=True):
    return tb._propose(lambda: actions.plan_archive(tb.c, machine_id, archive))


@tool("propose_update_machine", "SOẠN thao tác sửa thông tin thiết bị đo (chưa ghi). Bắt buộc có machine_id và ít nhất 1 trường cần sửa. "
      "Người dùng nói 'tôi' cho pic/calibrator → truyền đúng chữ 'tôi'. "
      "Không nhận status, hạn hiệu chuẩn, calibrationStatus, isMsa — các trường này đổi qua tool riêng.",
      {
          "machine_id": S,
          "pic": {**S, "description": "Tài khoản hoặc họ tên người phụ trách (thay cả danh sách, cách nhau dấu phẩy)"},
          "add_pic": {**S, "description": "Thêm một người vào danh sách người phụ trách hiện tại"},
          "calibrator": {**S, "description": "Người hoặc đơn vị hiệu chuẩn"},
          "machine_name": {**S, "description": "Tên thiết bị đo mới"},
          "model": {**S, "description": "Model mới"},
          "serial_number": {**S, "description": "Số serial / mã số mới"},
          "department_id": {**S, "description": "Mã hoặc tên bộ phận quản lý (vd PD, QA)"},
          "maker": {**S, "description": "Hãng sản xuất mới"},
          "spec": {**S, "description": "Thông số kỹ thuật mới"},
          "precision": {**S, "description": "Độ chính xác mới"},
          "applied_standard": {**S, "description": "Tiêu chuẩn áp dụng (ISO...)"},
          "note": {**S, "description": "Ghi chú mới"},
          "purpose": {**S, "description": "Mục đích sử dụng mới"},
          "project_name": {**S, "description": "Tên dự án mới"},
          "inspect_cycle": {"type": "integer", "description": "Chu kỳ kiểm tra/hiệu chuẩn mới tính bằng tháng (> 0)"},
      },
      ["machine_id"])
def propose_update_machine(tb, machine_id, pic=None, add_pic=None, calibrator=None,
                           machine_name=None, model=None, serial_number=None, department_id=None,
                           maker=None, spec=None, precision=None, applied_standard=None,
                           note=None, purpose=None, project_name=None, inspect_cycle=None):
    return tb._propose(lambda: actions.plan_update_machine(
        tb.c, machine_id,
        pic=pic, add_pic=add_pic, calibrator=calibrator,
        machine_name=machine_name, model=model, serial_number=serial_number,
        department_id=department_id, maker=maker, spec=spec, precision=precision,
        applied_standard=applied_standard, note=note, purpose=purpose,
        project_name=project_name, inspect_cycle=inspect_cycle,
    ))


@tool("suggest_machine_id", "Gợi ý mã máy kế tiếp cùng nhóm (CHỈ ĐỌC) từ một mã có sẵn, vd May11 → May12.",
      {"like": S}, ["like"])
def suggest_machine_id(tb, like):
    match = re.fullmatch(r"(.*?)(\d+)", like)
    if not match:
        return {"suggested": like + "1", "based_on": []}
    prefix, digits = match.groups()
    seen = []
    for mid in tb.machine_ids():
        candidate = re.fullmatch(r"(.*?)(\d+)", mid)
        if candidate and candidate.group(1).casefold() == prefix.casefold():
            seen.append((mid, int(candidate.group(2)), len(candidate.group(2))))
    n = max((item[1] for item in seen), default=int(digits)) + 1
    width = max((item[2] for item in seen), default=len(digits))
    based_on = [item[0] for item in sorted(seen, key=lambda item: item[1], reverse=True)[:3]]
    return {"suggested": prefix + f"{n:0{width}d}", "based_on": based_on}


@tool("prepare_form", "Mở form điền sẵn CHỈ KHI người dùng yêu cầu GHI (thêm máy, sửa thông tin thiết bị, nhập hiệu chuẩn, phán định, MSA, đổi trạng thái) mà còn thiếu trường bắt buộc (CHỈ ĐỌC, không soạn thao tác). KHÔNG dùng khi người dùng chỉ hỏi, đọc hay xem kết quả.", {"kind": {**S, "enum": list(forms.FORM_KINDS)},
      "machine_id": S, "like_machine_id": S,
      "initial": {"type": "object", "description": "giá trị điền sẵn nếu người dùng đã nêu trong câu, vd {'machine_name': '...', 'department_id': '...'}"}}, ["kind"])
def prepare_form(tb, kind, machine_id=None, like_machine_id=None, initial=None):
    init_data = forms.prefill(kind, initial or ({"machine_id": machine_id} if machine_id else {}))
    if initial:
        init_data.update(initial)
    if machine_id and "machine_id" not in init_data:
        init_data["machine_id"] = machine_id
    if like_machine_id and kind == "create_machine":
        rows = tb.c.rows("MSM_MACHINE_GET_001", {"machineId__eq": like_machine_id})
        if rows:
            init_data.update(forms.prefill_from_machine(rows[0]))
        init_data["machine_id"] = suggest_machine_id(tb, like_machine_id)["suggested"]
    elif machine_id and kind == "update_machine":
        rows = tb.c.rows("MSM_MACHINE_GET_001", {"machineId__eq": machine_id})
        if rows:
            init_data.update(forms.prefill_update_machine(rows[0]))
        init_data["machine_id"] = machine_id
    elif machine_id and kind == "record_calibration":
        rows = tb.c.rows("MSM_MACHINE_GET_001", {"machineId__eq": machine_id})
        if rows:
            init_data["applied_standard"] = rows[0].get("appliedStandard") or ""
        init_data.setdefault("calibration_date", rules.now().strftime("%Y-%m-%d"))
    # Caller-supplied initial values MUST win over DB prefill (EGM R4)
    if initial:
        init_data.update(initial)
    return {"form": {"kind": kind, "schema": forms.form_schema(kind), "initial": init_data}}
