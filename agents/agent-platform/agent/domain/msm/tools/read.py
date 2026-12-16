"""Tool đọc: gọi API/tài liệu ngay, không tạo thao tác chờ."""
from __future__ import annotations

import json

from .. import actions, config, rules, extract, kb
from ..insight import digest
from . import lookup
from .registry import tool


def _next_period(r: dict) -> int:
    """Kỳ đầu tiên chưa đủ plan+result (kỳ có thể nhập tiếp)."""
    plan, res = actions.parse_periods(r.get("planDateUnix")), actions.parse_periods(r.get("resultDateUnix"))
    k = 1
    while k in plan and k in res:
        k += 1
    return k
from .resolution import strip_conversational_fillers
from .views import llm_digest, table_view

S = {"type": "string"}


@tool("get_overview", "Tổng quan thiết bị đo: số máy theo trạng thái hiển thị (Overdue, Expiring soon, "
      "Start calibration, In progress, No need calibration), Active/Scrap/Broken/Unused.")
def get_overview(tb):
    rows = tb.c.rows("MSM_MACHINE_GET_001")
    cnt: dict[str, int] = {}
    st: dict[str, int] = {}
    for r in rows:
        cnt[rules.display_status(r)] = cnt.get(rules.display_status(r), 0) + 1
        st[r.get("status")] = st.get(r.get("status"), 0) + 1
    return {"total": len(rows), "by_display_status": cnt, "by_machine_status": st,
            "source": "MSM_MACHINE_GET_001 (live) + quy tắc trạng thái của web", "as_of": rules.now().isoformat(timespec="minutes")}


@tool("search_machines", "Tìm/lọc thiết bị đo đang theo dõi. Trả trạng thái đã tính lại như trên web. "
      "Dùng cho: máy quá hạn, sắp đến hạn N ngày, theo bộ phận, theo PIC, theo tên/mã/model.",
      {"text": {**S, "description": "chuỗi tìm trong mã/tên/model/serial (không bắt buộc)"},
       "display_status": {**S, "enum": ["Overdue", "Expiring soon", "Start calibration", "In progress",
                                         "No need calibration"]},
       "due_within_days": {"type": "integer", "description": "hạn hiệu chuẩn trong vòng N ngày tới"},
       "department": S, "pic": {**S, "description": "mã nhân viên phụ trách"},
       "status": {**S, "enum": ["Active", "Scrap", "Broken", "Unused"]},
       "archived": {"type": "boolean", "description": "true = tìm trong kho lưu trữ"}})
def search_machines(tb, text=None, display_status=None, due_within_days=None, department=None,
                    pic=None, status=None, archived=False):
    api = "MSM_MACHINE_ARCHIVE_GET_001" if archived else "MSM_MACHINE_GET_001"
    params = {}
    if status:
        params["status__eq"] = status
    rows = tb.c.rows(api, params)
    # department/pic khớp mờ qua danh mục MSM (FR-007); 0 khớp → gợi ý tên gần nhất.
    matched_depts = pic_codes = None
    if department:
        matched_depts = lookup.match_department(department, lookup.departments(tb))
        if not matched_depts:
            return {"count": 0, "suggestions": lookup.nearest_names(department, lookup.departments(tb)),
                    "source": api}
    if pic:
        people = lookup.match_person(pic, tb.users())
        if not people:
            return {"count": 0, "suggestions": lookup.nearest_people(pic, tb.users()), "source": api}
        pic_codes = {str(u.get("userName") or "").casefold() for u in people}
    out = []
    for r in rows:
        if text:
            t = text.lower()
            if not any(t in str(r.get(k) or "").lower() for k in ("machineId", "machineName", "model", "serialNumber")):
                continue
        if matched_depts is not None:
            mdepts = {d.strip().casefold() for d in str(r.get("departmentId") or "").split(",")}
            if not mdepts & {d.casefold() for d in matched_depts}:
                continue
        if pic_codes is not None:
            mpics = {p.strip().casefold() for p in str(r.get("pic") or "").split(",")}
            if not mpics & pic_codes:
                continue
        ds = rules.display_status(r)
        if display_status and ds != display_status:
            continue
        dl = rules.days_left(r)
        if due_within_days is not None and (dl is None or dl < 0 or dl > due_within_days or
                                            r.get("calibrationStatus") == "No need calibration"):
            continue
        v = rules.machine_view(r)
        v["pic"] = tb._name(r.get("pic"))
        out.append(v)
    out.sort(key=lambda v: (v.get("daysLeft") is None, v.get("daysLeft") or 0))
    result = {"count": len(out), "machines": out[:config.ROWS_TO_MODEL],
              "truncated": len(out) > config.ROWS_TO_MODEL, "source": api,
              "_view": table_view("machines", out, len(out), "Kết quả tìm máy"),
              "_llm": llm_digest("machines", out, len(out))}
    if matched_depts is not None and len(matched_depts) > 1:
        result["matched_departments"] = matched_depts
        result["note"] = (f"Khớp {len(matched_depts)} bộ phận: {', '.join(matched_depts)}"
                          " — hỏi người dùng nếu cần thu hẹp")
    return result


@tool("get_machine_detail", "Chi tiết 1 thiết bị: thông tin, chu kỳ đang mở, lịch sử hiệu chuẩn/phán định, PIC.",
      {"machine_id": S}, ["machine_id"])
def get_machine_detail(tb, machine_id):
    rows = tb.c.rows("MSM_MACHINE_GET_001", {"machineId__eq": machine_id})
    archived = False
    if not rows:
        rows = tb.c.rows("MSM_MACHINE_ARCHIVE_GET_001", {"machineId__eq": machine_id})
        archived = bool(rows)
    if not rows:
        near = tb.c.rows("MSM_MACHINE_GET_001", {"machineId__icontains": machine_id})
        return {"found": False, "suggestions": [r["machineId"] for r in near[:8]]}
    m = rows[0]
    v = rules.machine_view(m)
    v["pic"] = m.get("pic")
    v["pic_name"] = tb._name(m.get("pic"))
    op = tb.c.rows("MSM_MACHINE_CALIB_JUDGE_GET_001", {"machineId": machine_id})
    hist = tb.c.rows("MSM_MACHINE_CALIB_JUDGE_GET_002", {"machineId": machine_id})
    open_row = rules.calib_view(op[0]) if op else None
    stage = "không có chu kỳ mở"
    if open_row:
        if not open_row.get("calibrationUnit"):
            stage = "chờ nhập hiệu chuẩn"
        elif open_row.get("isDraft") == "Y":
            stage = "đã có phán định NHÁP — chờ chốt chính thức"
        else:
            stage = "đã nhập hiệu chuẩn — chờ phán định"
    return {"found": True, "archived": archived, "machine": v, "nextDueDateAfterThisCycle": rules.to_date(m.get("nextDueDate")),
            "currentCycle": open_row, "currentStage": stage,
            "history": [rules.calib_view(h) for h in hist][:10], "historyCount": len(hist)}


@tool("get_calibration_plan", "Kế hoạch hiệu chuẩn theo tháng (lịch Plan): máy nào đến hạn trong tháng.",
      {"month": {**S, "description": "tháng dạng YYYY-MM (VD: 2026-11) hoặc từ tương đối ('tháng này', 'tháng trước', 'tháng sau')"}},
      ["month"])
def get_calibration_plan(tb, month):
    month = rules.normalize_month(month)
    rows = tb.c.rows("MSM_MACHINE_CALIB_JUDGE_GET_003")
    out = []
    for r in rows:
        d = rules.to_date(r.get("nextCalibrationHistory") or r.get("nextCalibration"))
        if d and d.startswith(month):
            out.append({k: r.get(k) for k in ("machineId", "machineName", "departmentName", "pic", "status",
                                              "calibrationStatus") if r.get(k) not in (None, "")} | {"due": d})
    return {"month": month, "count": len(out), "items": out[:config.ROWS_TO_MODEL],
            "truncated": len(out) > config.ROWS_TO_MODEL,
            "source": "MSM_MACHINE_CALIB_JUDGE_GET_003",
            "_view": table_view("plan", out, len(out), f"Kế hoạch hiệu chuẩn {month}"),
            "_llm": llm_digest("plan", out, len(out))}


@tool("get_msa_plan", "Kế hoạch/kết quả MSA theo năm (mỗi dòng = máy × đối tượng Man/Instrument/Meter; "
      "các kỳ mã hoá 'kỳ:ngày').", {"year": {"type": "integer", "description": "năm dạng YYYY (VD: 2026) hoặc từ tương đối ('năm nay', 'năm trước', 'năm sau')"}, "machine_id": S}, ["year"])
def get_msa_plan(tb, year, machine_id=None):
    raw_year = rules._fold(str(year).strip().rstrip("?.!"))
    if raw_year in ("nam nay",):
        year = rules.now().year
    elif raw_year in ("nam truoc", "nam ngoai"):
        year = rules.now().year - 1
    elif raw_year in ("nam sau", "nam toi"):
        year = rules.now().year + 1
    else:
        try:
            year = int(raw_year)
        except (TypeError, ValueError):
            raise ValueError(f"Năm không hợp lệ: {year!r} — dùng dạng 2026 hoặc 26")
    if year < 100:
        year += 2000
    if not 2000 <= year <= 2100:
        raise ValueError(f"Năm ngoài phạm vi hợp lệ: {year!r}")
    params = {"year__eq": year}
    if machine_id:
        params["machineId__eq"] = machine_id
    rows = tb.c.rows("MSA_JUDGE_GET_001", params)

    def periods(s):
        if not s:
            return {}
        out = {}
        for part in str(s).split(","):
            if ":" in part:
                k, v = part.split(":", 1)
                out[f"kỳ {k}"] = rules.to_date(v)
        return out
    items = [{"machineId": r.get("machineId"), "object": r.get("object"), "year": r.get("year"),
              "nextEditablePeriod": _next_period(r),
              "plan": periods(r.get("planDateUnix")), "result": periods(r.get("resultDateUnix")),
              "isJudgeOk": r.get("isJudgeOk"), "conclusion": r.get("conclusion")} for r in rows]
    return {"year": year, "count": len(items), "items": items[:config.ROWS_TO_MODEL],
            "truncated": len(items) > config.ROWS_TO_MODEL, "source": "MSA_JUDGE_GET_001",
            "_view": table_view("msa", items, len(items), f"MSA {year}"),
            "_llm": llm_digest("msa", items, len(items))}


_SELF_REF_PIC = {"toi", "minh", "me", "ban than", "cua toi", "cua minh", "i", "myself", "my"}

@tool("get_daily_digest", "Bản tin buổi sáng (CHỈ ĐỌC) theo người phụ trách: máy quá hạn, sắp đến hạn "
      f"(≤{config.EXPIRING_DAYS} ngày), đang hiệu chuẩn kèm bước kế tiếp, và các kỳ MSA đến hạn/đã qua "
      "nhưng chưa có kết quả. Không truyền pic → dùng tài khoản đang đăng nhập; tài khoản admin → bản tổng "
      "hợp toàn bộ. Dùng khi người dùng hỏi 'bản tin hôm nay', 'tóm tắt việc cần làm hôm nay'.",
      {"pic": {**S, "description": "mã nhân viên thật (bỏ trống = tài khoản hiện tại; admin = toàn bộ); "
                                  "KHÔNG truyền chữ 'tôi'/'mình'"}})
def get_daily_digest(tb, pic=None):
    """Bản tin gọn cho LLM: giữ tối đa 15 mục/nhóm, kèm cờ truncated."""
    # Model đôi khi chép chữ "tôi"/"mình" vào pic; đó là tự chỉ, không phải mã PIC.
    if isinstance(pic, str):
        pic = pic.strip()
        if " ".join(rules._fold(pic).split()) in _SELF_REF_PIC:
            pic = None
    limit = 15
    d = digest.build_digest(tb.c, pic)
    truncated = False
    pics = []
    for p in d["pics"]:
        cp = {k: p[k] for k in ("pic", "name", "email", "counts")}
        for g in digest.GROUPS:
            items = p.get(g) or []
            cp[g] = items[:limit]
            cp[g + "Truncated"] = len(items) > limit
            truncated = truncated or len(items) > limit
        pics.append(cp)
    t = d["totals"]
    scope = d["scope"]
    if scope.get("mode") == "ALL":
        summary = (f"Bản tin {d['asOf']} — toàn bộ: {t['overdue']} máy Overdue (quá hạn), "
                   f"{t['expiringSoon']} sắp đến hạn, {t['inProgress']} đang hiệu chuẩn, "
                   f"{t['msa']} mục MSA cần xử lý.")
    else:
        names = ", ".join(f"{p['pic']} ({p['name']})" for p in d["pics"]) or str(scope.get("pic"))
        summary = (f"Bản tin {d['asOf']} — {names}: {t['overdue']} máy Overdue (quá hạn), "
                   f"{t['expiringSoon']} sắp đến hạn, {t['inProgress']} đang hiệu chuẩn, "
                   f"{t['msa']} mục MSA cần xử lý.")
    # Bảng gộp mọi nhóm (cột giữ nguyên như kind `machines`), dựng từ dữ liệu ĐẦY ĐỦ trước khi cắt 15/nhóm.
    group_label = {"overdue": "Overdue", "expiringSoon": "Expiring soon",
                   "inProgress": "In progress", "msa": "MSA"}
    all_rows = []
    for p in d["pics"]:
        pic_label = f'{p["pic"]} ({p["name"]})' if p.get("pic") else (p.get("name") or "")
        for g in digest.GROUPS:
            for it in p.get(g) or []:
                all_rows.append({"machineId": it.get("machineId"), "machineName": it.get("machineName"),
                                 "displayStatus": group_label[g], "currentDueDate": it.get("currentDueDate"),
                                  "daysLeft": it.get("daysLeft"), "pic": pic_label,
                                  "departmentId": it.get("departmentId") or ""})
    return {"summary": summary, "generatedAt": d["generatedAt"], "asOf": d["asOf"], "scope": scope,
            "totals": t, "link": d["link"], "note": d["note"], "pics": pics,
            "truncated": truncated, "source": d["source"],
            "_view": table_view("machines", all_rows, len(all_rows), "Bản tin hôm nay"),
            "_llm": llm_digest("machines", all_rows, len(all_rows))}


@tool("find_person", "Tra nhân viên theo mã hoặc tên (họ tên, email, bộ phận).", {"query": S}, ["query"])
def find_person(tb, query):
    hits = lookup.match_person(query, tb.users())
    clean_q = strip_conversational_fillers(query)
    people = [{k: u.get(k) for k in ("userName", "fullName", "email", "divisionName")}
              for u in hits[:10]]
    out = {"count": len(hits), "people": people,
           "_view": table_view("people", people, len(hits), "Nhân viên"),
           "_llm": llm_digest("people", people, len(hits))}
    if not hits:
        out["suggestions"] = lookup.nearest_people(clean_q, tb.users())
    return out


@tool("get_alert_recipients", "Danh sách email cố định nhận cảnh báo hiệu chuẩn (ngoài PIC của từng máy).")
def get_alert_recipients(tb):
    rows = tb.c.rows("MSM_USER_EMAIL_GET_001")
    return {"fixed_recipients": [{k: r.get(k) for k in ("userName", "email", "sendEmail")} for r in rows],
            "note": "Ngoài danh sách này, PIC của từng máy cũng nhận nhắc lịch (theo HDSD)."}


@tool("read_uploaded_certificate", "Đọc (OCR/vision) các chứng chỉ hiệu chuẩn người dùng vừa tải lên chat: số chứng chỉ, "
      "đơn vị, mã máy, ngày hiệu chuẩn, hạn kế tiếp, kết quả ĐẠT/KHÔNG ĐẠT, kèm đối chiếu với dữ liệu MSM. "
      "Gọi khi người dùng gửi chứng chỉ và nhờ nhập/phán định theo chứng chỉ.")
def read_uploaded_certificate(tb):
    if not tb.uploads:
        return {"error": "NO_FILE", "message": "Chưa có file nào được tải lên chat (nút đính kèm hoặc kéo-thả)."}
    if tb.llm is None:
        return {"error": "NO_VISION", "message": "Agent chưa gắn LLM vision"}
    out = []
    for u in tb.uploads:
        if not u.get("data"):
            out.append({"file": u["name"], "error": "Không còn nội dung file để đọc"})
            continue
        if "fields" not in u:
            try:
                u["fields"] = extract.extract_certificate(tb.llm, u["data"], u["mime"], u["name"])
            except Exception as e:  # noqa: BLE001
                out.append({"file": u["name"], "error": f"Không đọc được: {e}"})
                continue
        f = u["fields"]
        mid = f.get("machine_id")
        m = None
        if mid:
            rows = tb.c.rows("MSM_MACHINE_GET_001", {"machineId__eq": mid})
            m = rows[0] if rows else None
        if m is None and f.get("serial"):
            rows = tb.c.rows("MSM_MACHINE_GET_001", {"serialNumber__eq": f["serial"]})
            m = rows[0] if len(rows) == 1 else None
        warn = extract.cross_check(f, m)
        hint = None
        if m and f.get("calibration_unit") and f.get("calibration_date"):
            hint = (f"propose_record_calibration(machine_id='{m['machineId']}', calibration_unit='{f['calibration_unit']}', "
                    f"calibration_date='{f['calibration_date']}'"
                    + (f", next_due_date='{f['next_due_date']}'" if f.get("next_due_date") else "") + ")")
            if f.get("result") == "PASS":
                hint += " rồi (sau khi người dùng xác nhận) propose_judge(effective='Y')"
            elif f.get("result") == "FAIL":
                hint += " rồi propose_judge(effective='N') — cần hỏi ngày hẹn hiệu chuẩn lại"
        out.append({"file": u["name"], "fields": {k: v for k, v in f.items() if v not in (None, "")},
                    "matchedMachine": m and m.get("machineId"), "warnings": warn, "suggested": hint})
    return {"certificates": out,
            "next": "Nếu người dùng đã nhờ nhập/phán định theo chứng chỉ → GỌI NGAY tool trong `suggested` "
                    "(thẻ xác nhận chính là bước người dùng kiểm tra). Nếu chỉ hỏi → tóm tắt kết quả đọc được."}


def docs_payload(hits: list[dict]) -> dict:
    chunks: list[dict] = []
    for h in hits:
        u = h.get("url") or ""
        c = {
            "topic": h.get("topic", ""),
            "section": h.get("section", ""),
            "url": config.WEB_URL + u if u else "",
            "chat": h.get("chat", "none"),
            "text": (h.get("text") or "")[:1200],
        }
        if len(json.dumps({"chunks": chunks + [c]}, ensure_ascii=False)) > 7000:
            break
        chunks.append(c)
    return {"chunks": chunks}


@tool("check_permission", "Kiểm tra người dùng hiện tại có quyền thao tác (thêm/sửa/hiệu chuẩn/phán định) không.")
def check_permission(tb):
    ok, why = tb.has_permission()
    return {"user": tb.c.username, "canWrite": ok, "evidence": why}


NO_DOCS_MESSAGE = "Tài liệu hệ thống MSM không có thông tin về nội dung này."


@tool("search_docs", "Tra hướng dẫn sử dụng, quy tắc nghiệp vụ, phân quyền trong tài liệu HDSD. "
      "Dùng khi người dùng hỏi 'làm thế nào', 'tại sao lỗi', 'quy tắc'. KHÔNG dùng để lấy số liệu thiết bị (số lượng, ngày hạn, danh sách máy).", {"query": S}, ["query"])
def search_docs(tb, query):
    hits = tb.kb.search(query, k=5) if tb.kb else []
    kept = [h for h in hits if kb.relevant(h, query)]
    if not kept:
        kb.log_gate("L2", hits, 0, 0, "abstain", query=query)
        return {"found": False, "chunks": [], "message": NO_DOCS_MESSAGE}
    payload = docs_payload(kept)
    delivered = len(payload["chunks"])
    decision = "keep" if len(kept) == len(hits) else "drop_tail"
    kb.log_gate("L2", hits, len(kept), delivered, decision, query=query)
    return {"found": True, **payload}


PAGE_ROUTES = {
    "machine_list": ("/app/msm-machine/msm-machine-list", "Danh sách thiết bị"),
    "calib_trace_diagram": ("/app/msm-machine/msm-calib-trace-diagram", "Sơ đồ dẫn chuẩn"),
    "msa_plan": ("/app/msm-machine/msa-plan", "Kế hoạch MSA"),
    "machine_archive": ("/app/msm-machine/msm-machine-archive", "Lưu trữ thiết bị"),
    "msa_machine_list": ("/app/msm-machine/msa-machine-list", "Danh sách máy MSA"),
    "msa_machine_archive": ("/app/msm-machine/msa-machine-archive", "Lưu trữ MSA"),
    "home": ("/app/home-page/", "Trang chủ"),
    "plan": ("/app/msm-machine/", "Kế hoạch hiệu chuẩn"),
    "system_management": ("/app/system-management/", "Quản lý người dùng"),
}

# Trang gắn máy: cần machine_id, URL mang route-data giống machine_detail.
MACHINE_PAGE_ROUTES = {
    "machine_detail": ("/app/msm-machine/msm-machine-list/msm-machine-detail", "Chi tiết máy {mid}"),
    "machine_calibration": ("/app/msm-machine/msm-machine-list/msm-machine-calibration", "Hiệu chuẩn máy {mid}"),
    "machine_history": ("/app/msm-machine/msm-machine-list/msm-machine-history", "Lịch sử máy {mid}"),
    "msa_machine_detail": ("/app/msm-machine/msa-machine-list/msa-machine-detail", "Chi tiết máy MSA {mid}"),
    "msa_plan_detail": ("/app/msm-machine/msa-plan/msa-plan-detail", "Kế hoạch MSA máy {mid}"),
}


@tool("navigate_page", "Chuyển trang/màn hình web MSM sang màn hình nghiệp vụ ('machine_list', 'calib_trace_diagram', 'msa_plan', 'machine_archive', 'msa_machine_list', 'msa_machine_archive', 'home', 'plan', 'system_management') hoặc màn hình gắn máy, cần machine_id ('machine_detail', 'machine_calibration', 'machine_history', 'msa_machine_detail', 'msa_plan_detail'). Dùng khi người dùng bảo 'mở', 'vào', 'chuyển sang' một trang hoặc xem chi tiết một máy.",
      {"target": S, "machine_id": S}, ["target"])
def navigate_page(tb, target, machine_id=None):
    import json
    import urllib.parse
    target = (target or "").strip().lower()
    mid = (machine_id or "").strip()
    if mid and target not in MACHINE_PAGE_ROUTES:   # giữ hành vi cũ: có mã máy thì mở chi tiết máy
        target = "machine_detail"
    if not target:
        target = "machine_detail"
    if target in MACHINE_PAGE_ROUTES:
        if not mid:
            return {"error": "CLARIFY_REQUIRED", "message": "Cần mã máy để mở màn hình này.",
                    "next": "Hỏi người dùng mã máy"}
        path, title_tpl = MACHINE_PAGE_ROUTES[target]
        rd = urllib.parse.quote(json.dumps({"machineData": {"machineId": mid}}))
        title = title_tpl.format(mid=mid)
        return {"nav": {"url": f"{path}?route-data={rd}", "title": title, "target": target},
                "message": f"Đang chuyển đến màn hình {title}…"}
    if target not in PAGE_ROUTES:
        known = ", ".join(list(PAGE_ROUTES) + list(MACHINE_PAGE_ROUTES))
        return {"error": "CLARIFY_REQUIRED",
                "message": f"Không có màn hình tên này; các màn hình: {known}",
                "next": "Hỏi người dùng muốn mở màn hình nào"}
    path, title = PAGE_ROUTES[target]
    return {"nav": {"url": path, "title": title, "target": target}, "message": f"Đang chuyển đến màn hình {title}…"}

