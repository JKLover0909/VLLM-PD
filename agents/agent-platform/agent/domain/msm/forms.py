"""Form schemas and conversions for write actions."""
from __future__ import annotations

FORM_KINDS = ("create_machine", "record_calibration", "judge", "msa_period", "change_status",
              "update_machine")
KIND_TOOL = {"create_machine": "propose_create_machine", "record_calibration": "propose_record_calibration",
             "judge": "propose_judge", "msa_period": "propose_msa_period",
             "change_status": "propose_change_status", "update_machine": "propose_update_machine"}
KIND_OF_TOOL = {v: k for k, v in KIND_TOOL.items()} | {"propose_activate": "change_status"}


def _field(name, label=None, typ="text", required=False, default=None, options=None, source=None,
           option_labels=None, readonly=False):
    return {"name": name, "label": label or name, "type": typ, "required": required,
            "default": default, "options": options, "source": source,
            **({"option_labels": option_labels} if option_labels is not None else {}),
            **({"readonly": True} if readonly else {})}


_SCHEMAS = {
    "create_machine": ("Thêm thiết bị", [
        _field("machine_id", "Mã máy", required=True), _field("machine_name", "Tên thiết bị", required=True),
        _field("model", "Kiểu máy (model)", required=True), _field("serial_number", "Số serial", required=True),
        _field("pic", "Người phụ trách", required=True, source="users"), _field("project_name", "Dự án", required=True),
        _field("department_id", "Bộ phận", required=True, source="departments"), _field("spec", "Thông số", required=True),
        _field("precision", "Độ chính xác", required=True), _field("maker", "Hãng sản xuất", required=True),
        _field("applied_standard", "Tiêu chuẩn áp dụng", required=True),
        _field("need_calibration", "Cần hiệu chuẩn", "select", True, "Y", ["Y", "N"],
               option_labels={"Y": "Có", "N": "Không"}),
        _field("next_calibration", "Hạn hiệu chuẩn", "date"), _field("inspect_cycle", "Chu kỳ (tháng)", "int"),
        _field("note", "Ghi chú")]),
    "record_calibration": ("Nhập kết quả hiệu chuẩn", [
        _field("machine_id", "Mã máy", required=True), _field("calibration_unit", "Đơn vị hiệu chuẩn", required=True),
        _field("calibration_date", "Ngày hiệu chuẩn", "date", True),
        _field("applied_standard", "Tiêu chuẩn áp dụng", "text", True), _field("next_due_date", "Hạn kế tiếp", "date"),
        _field("note", "Ghi chú"), _field("attach_uploaded_as", "File vừa tải lên", "select", default="none",
               options=["certificate", "record_sheet", "none"],
               option_labels={"certificate": "Chứng chỉ", "record_sheet": "Biên bản", "none": "Không đính kèm"})]),
    "judge": ("Phán định", [_field("machine_id", "Mã máy", required=True),
        _field("effective", "Kết quả", "select", True, options=["Y", "N"],
               option_labels={"Y": "Đạt", "N": "Không đạt"}),
        _field("official", "Chốt chính thức", "bool", default=True), _field("reschedule_date", "Ngày hẹn hiệu chuẩn lại", "date"),
        _field("note", "Ghi chú"), _field("attach_uploaded", "Đính kèm file vừa tải lên", "bool", default=False)]),
    "msa_period": ("Ghi MSA một kỳ", [_field("machine_id", "Mã máy", required=True), _field("year", "Năm", "int", True),
        _field("period", "Kỳ", "int", True), _field("plan_date", "Ngày kế hoạch", "date"),
        _field("result_date", "Ngày kết quả", "date"), _field("conclusion", "Kết luận"),
        _field("is_judge_ok", "Phán định", "select", options=["Y", "N"],
               option_labels={"Y": "OK", "N": "NG"})]),
    "change_status": ("Đổi trạng thái", [_field("machine_id", "Mã máy", required=True),
        _field("status", "Trạng thái mới", "select", True, options=["Scrap", "Broken", "Unused", "Active"],
               option_labels={"Scrap": "Thanh lý", "Broken": "Hỏng", "Unused": "Không dùng", "Active": "Đang dùng"}),
        _field("need_calibration", "Cần hiệu chuẩn", "select", default="Y", options=["Y", "N"],
               option_labels={"Y": "Có", "N": "Không"}),
        _field("next_calibration", "Hạn hiệu chuẩn", "date"), _field("inspect_cycle", "Chu kỳ (tháng)", "int")]),
    "update_machine": ("Sửa thông tin thiết bị", [
        _field("machine_id", "Mã máy", required=True, readonly=True),
        _field("machine_name", "Tên thiết bị"), _field("model", "Kiểu máy (model)"),
        _field("serial_number", "Số serial"), _field("pic", "Người phụ trách", source="users"),
        _field("calibrator", "Người/đơn vị hiệu chuẩn"),
        _field("department_id", "Bộ phận", source="departments"), _field("spec", "Thông số"),
        _field("precision", "Độ chính xác"), _field("maker", "Hãng sản xuất"),
        _field("applied_standard", "Tiêu chuẩn áp dụng"), _field("inspect_cycle", "Chu kỳ (tháng)", typ="int"),
        _field("note", "Ghi chú"), _field("purpose", "Mục đích sử dụng"),
        _field("project_name", "Dự án")])}


def form_schema(kind: str) -> dict:
    title, fields = _SCHEMAS[kind]
    return {"kind": kind, "title": title, "fields": [dict(f) for f in fields]}


def prefill(kind: str, overrides: dict | None = None) -> dict:
    fields = form_schema(kind)["fields"]
    out = {f["name"]: f["default"] for f in fields if f["default"] is not None}
    for k, v in (overrides or {}).items():
        if k in {f["name"] for f in fields} and v not in (None, ""):
            out[k] = v
    return out


def prefill_from_machine(machine: dict) -> dict:
    mapping = {"machineName": "machine_name", "model": "model", "pic": "pic", "projectName": "project_name",
               "departmentId": "department_id", "spec": "spec", "precision": "precision", "maker": "maker",
               "appliedStandard": "applied_standard"}
    out = {v: machine[k] for k, v in mapping.items() if machine.get(k) is not None}
    out["need_calibration"] = "N" if machine.get("calibrationStatus") == "No need calibration" else "Y"
    if machine.get("inspectCycle") is not None:
        out["inspect_cycle"] = machine["inspectCycle"]
    return out


def prefill_update_machine(machine: dict) -> dict:
    mapping = {
        "machineName": "machine_name", "model": "model", "serialNumber": "serial_number",
        "pic": "pic", "calibrator": "calibrator", "projectName": "project_name",
        "departmentId": "department_id", "spec": "spec", "precision": "precision",
        "maker": "maker", "appliedStandard": "applied_standard", "note": "note",
        "purpose": "purpose",
    }
    out = {v: machine[k] for k, v in mapping.items() if machine.get(k) is not None}
    if machine.get("inspectCycle") is not None:
        out["inspect_cycle"] = machine["inspectCycle"]
    return out


def to_tool_args(kind: str, values: dict) -> tuple[str, dict]:
    fields = form_schema(kind)["fields"]
    args = {}
    for f in fields:
        name, value = f["name"], values.get(f["name"])
        if value in (None, ""):
            continue
        if f["type"] == "int":
            try:
                value = int(value)
            except (TypeError, ValueError):
                from .actions import ValidationError
                raise ValidationError(f"{f['label']} phải là số nguyên", field=name) from None
        elif f["type"] == "bool" and isinstance(value, str):
            value = value.lower() in ("1", "true", "yes", "on")
        args[name] = value
    if kind == "update_machine":
        if values.get("machine_id") in (None, ""):
            from .actions import ValidationError
            raise ValidationError("Mã máy là bắt buộc", field="machine_id")
    if kind == "record_calibration":
        args.setdefault("attach_uploaded_as", "none")
    if kind == "judge":
        args.setdefault("attach_uploaded", False)
    if kind == "change_status":
        if args.get("status") == "Active":
            return "propose_activate", {k: v for k, v in args.items() if k in
                                         ("machine_id", "need_calibration", "next_calibration", "inspect_cycle")}
        return "propose_change_status", {k: args[k] for k in ("machine_id", "status") if k in args}
    return KIND_TOOL[kind], args


def field_errors(kind: str, out: dict) -> dict:
    names = {f["name"] for f in form_schema(kind)["fields"]}
    field = out.get("field")
    return {field: out.get("message", "")} if field in names else {"_form": out.get("message") or "Dữ liệu không hợp lệ"}


_CAMEL = {"machineId": "machine_id", "machineName": "machine_name", "serialNumber": "serial_number",
          "projectName": "project_name", "departmentId": "department_id", "appliedStandard": "applied_standard",
          "needCalibration": "need_calibration", "nextCalibration": "next_calibration", "inspectCycle": "inspect_cycle",
          "calibrationUnit": "calibration_unit", "calibrationDate": "calibration_date", "nextDueDate": "next_due_date",
          "isJudgeOk": "is_judge_ok"}


def _camel_values(data):
    return {_CAMEL.get(k, k): v for k, v in data.items()}


def initial_from_card(preview: dict) -> tuple[str, dict] | None:
    kind, params = preview["kind"], preview.get("params") or {}
    if kind == "create_machine":
        return kind, {k: v for k, v in _camel_values(params.get("m") or {}).items() if v is not None}
    if kind == "activate":
        return "change_status", {k: v for k, v in {"machine_id": params.get("machine_id"), "status": "Active",
            "need_calibration": params.get("need_calibration"), "next_calibration": params.get("next_calibration"),
            "inspect_cycle": params.get("inspect_cycle")}.items() if v is not None}
    if kind in FORM_KINDS:
        return kind, {k: v for k, v in params.items()
                      if k in {f["name"] for f in form_schema(kind)["fields"]} and v is not None}
    return None


def extract_form(tool: str, out) -> dict | None:
    """Form to show after form preparation or validation response."""
    try:
        if not isinstance(out, dict):
            return None
        if tool == "prepare_form" and "form" in out:
            return out["form"]
        kind = KIND_OF_TOOL.get(tool)
        if kind and out.get("error") == "VALIDATION" and "args" in out:
            initial = prefill(kind, out["args"])
            if tool == "propose_activate":
                initial["status"] = "Active"
            return {"kind": kind, "schema": form_schema(kind), "initial": initial,
                    "errors": field_errors(kind, out)}
    except (KeyError, TypeError, ValueError):
        return None
    return None
