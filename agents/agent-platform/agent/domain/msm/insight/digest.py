"""Bản tin buổi sáng (daily digest) — tác vụ CHỦ ĐỘNG, CHỈ ĐỌC dữ liệu MSM/MSA.

Gom việc theo PIC: máy quá hạn, sắp đến hạn (≤ EXPIRING_DAYS), đang hiệu chuẩn + bước kế tiếp,
và các kỳ MSA có ngày kế hoạch trong 30 ngày tới (hoặc đã qua) nhưng chưa có ngày kết quả.
Không ghi dữ liệu, không gửi email — việc gửi do kênh bên ngoài quyết định.
"""
from __future__ import annotations

import datetime as dt
import html
from collections import defaultdict

from .. import actions, config, rules
from ..client import MsmApiError, MsmClient
from ..trace import log

DIGEST_PATH = "/app/msm-machine/msm-machine-list"
DIGEST_LINK = f"{config.WEB_URL}{DIGEST_PATH}"
MSA_HORIZON_DAYS = 30
GROUPS = ("overdue", "expiringSoon", "inProgress", "msa")
GROUP_TITLES = {
    "overdue": "Overdue (quá hạn hiệu chuẩn)",
    "expiringSoon": f"Expiring soon (sắp đến hạn ≤{config.EXPIRING_DAYS} ngày)",
    "inProgress": "In progress (đang hiệu chuẩn)",
    "msa": "MSA đến hạn chưa có kết quả",
}


def _as_date(today) -> dt.date:
    if today is None:
        return rules.now().date()
    if isinstance(today, dt.datetime):
        return today.date()
    if isinstance(today, dt.date):
        return today
    return dt.date.fromisoformat(str(today))


def _pic_codes(raw) -> list[str]:
    """Cột `pic` có thể chứa nhiều mã ngăn bằng dấu phẩy (vd '004970,018137')."""
    seen, out = set(), []
    for part in str(raw or "").split(","):
        code = part.strip()
        if code and code.lower() not in seen:
            seen.add(code.lower())
            out.append(code)
    return out


def _user_map(client: MsmClient) -> dict[str, dict]:
    try:
        rows = client.rows("SLM_USER_GET_001")
    except MsmApiError as e:  # không để lỗi tra tên làm hỏng bản tin
        log("digest.users.error", error=str(e)[:160])
        return {}
    out: dict[str, dict] = {}
    for r in rows:
        key = (r.get("userName") or "").strip().lower()
        if key:
            out[key] = {"name": r.get("fullName") or r.get("userName"), "email": r.get("email") or ""}
    return out


def _calib_stage(client: MsmClient, machine_id: str) -> str:
    """Suy ra giai đoạn hiện tại giống tools.Toolbox.t_get_machine_detail.
    Chỉ gọi cho máy In progress / Overdue (giới hạn số request)."""
    try:
        rows = client.rows("MSM_MACHINE_CALIB_JUDGE_GET_001", {"machineId": machine_id})
    except MsmApiError as e:
        log("digest.calib.error", machine=machine_id, error=str(e)[:160])
        return "không xác định được giai đoạn"
    if not rows:
        return "không có chu kỳ mở"
    v = rules.calib_view(rows[0])
    if not v.get("calibrationUnit"):
        return "chờ nhập hiệu chuẩn"
    if v.get("isDraft") == "Y":
        return "phán định nháp — chờ chốt chính thức"
    return "chờ phán định"


def _calib_step(stage: str, overdue: bool = False) -> str:
    urgent = " ngay" if overdue else ""
    if stage == "chờ nhập hiệu chuẩn":
        return f"Nhập kết quả hiệu chuẩn{urgent}"
    if stage == "chờ phán định":
        return f"Phán định kết quả hiệu chuẩn{urgent}"
    if stage.startswith("phán định nháp"):
        return f"Chốt phán định chính thức{urgent}"
    if stage == "không có chu kỳ mở":
        return f"Kiểm tra và tạo/nhập chu kỳ hiệu chuẩn{urgent}"
    return f"Kiểm tra chu kỳ hiệu chuẩn và xử lý{urgent}"


def _machine_item(m: dict, stage: str | None, next_step: str) -> dict:
    return {"machineId": m.get("machineId"), "machineName": m.get("machineName"),
            "currentDueDate": rules.to_date(m.get("nextCalibration")),
            "daysLeft": rules.days_left(m), "stage": stage, "nextStep": next_step,
            "departmentId": m.get("departmentId") or "",
            "link": DIGEST_LINK}


def build_digest(client: MsmClient, pic: str | None = None, today=None) -> dict:
    """Gom bản tin theo PIC. `pic=None` → tài khoản đang đăng nhập; admin → toàn bộ."""
    today = _as_date(today)
    is_admin = (client.username or "").lower() in config.BYPASS_ADMIN
    requested = (pic or "").strip()
    scope_pic = requested or (None if is_admin else (client.username or ""))

    machines = client.rows("MSM_MACHINE_GET_001")
    users = _user_map(client)
    buckets: dict[str, dict[str, list]] = defaultdict(lambda: {g: [] for g in GROUPS})

    def targets_for(raw_pic) -> list[str]:
        codes = _pic_codes(raw_pic)
        if scope_pic:
            for code in codes:
                if code.lower() == scope_pic.lower():
                    return [code]
            return []
        return codes or [""]

    for m in machines:
        targets = targets_for(m.get("pic"))
        if not targets:
            continue
        status = rules.display_status(m, today)
        if status == "Overdue":
            stage = _calib_stage(client, m.get("machineId"))
            item = _machine_item(m, stage, _calib_step(stage, overdue=True))
            for code in targets:
                buckets[code]["overdue"].append(item)
        elif status == "Expiring soon":
            due = rules.to_date(m.get("nextCalibration")) or "?"
            item = _machine_item(m, None, f"Lên lịch và nhập kết quả hiệu chuẩn trước {due}")
            for code in targets:
                buckets[code]["expiringSoon"].append(item)
        elif status == "In progress":
            stage = _calib_stage(client, m.get("machineId"))
            item = _machine_item(m, stage, _calib_step(stage))
            for code in targets:
                buckets[code]["inProgress"].append(item)

    by_id = {m.get("machineId"): m for m in machines if m.get("machineId")}
    msa_rows: list[dict] = []
    managers: dict[tuple, str] = {}               # (machineId, year) → MANAGER_ID của MSA_MACHINE
    for year in (today.year, today.year + 1):
        try:
            msa_rows += client.rows("MSA_JUDGE_GET_001", {"year__eq": year})
            for mm in client.rows("MSA_MACHINE_GET_001", {"year__eq": year}):
                managers[(mm.get("machineId"), mm.get("year"))] = mm.get("managerId") or ""
        except MsmApiError as e:
            log("digest.msa.error", year=year, error=str(e)[:160])
    horizon = today + dt.timedelta(days=MSA_HORIZON_DAYS)
    for r in msa_rows:
        mid = r.get("machineId")
        m = by_id.get(mid) or {"machineId": mid, "machineName": r.get("machineName")}
        # KB 03: nhắc MSA gửi MANAGER_ID (MSA_MACHINE); máy MSA độc lập (LINK_MSM='N') không có PIC MSM
        targets = targets_for(managers.get((mid, r.get("year"))) or m.get("pic"))
        if not targets:
            continue
        plan = actions.parse_periods(r.get("planDateUnix"))
        result = actions.parse_periods(r.get("resultDateUnix"))
        for period in sorted(plan):
            if period in result:                       # đã có ngày kết quả
                continue
            plan_date = dt.datetime.fromtimestamp(plan[period], rules.TZ).date()
            if plan_date > horizon:                    # chỉ lấy trong 30 ngày tới (hoặc đã qua)
                continue
            days = (plan_date - today).days
            label = f"kỳ {period}" + (f" — {r.get('object')}" if r.get("object") else "")
            step = (f"Quá hạn: nhập ngày kết quả MSA {label}" if days < 0
                    else f"Nhập ngày kết quả MSA {label}")
            item = {"machineId": mid,
                    "machineName": r.get("machineName") or m.get("machineName"),
                     "currentDueDate": plan_date.isoformat(), "daysLeft": days,
                     "departmentId": m.get("departmentId") or "",
                     "year": r.get("year"), "period": period, "object": r.get("object"),
                    "nextStep": step, "link": DIGEST_LINK}
            for code in targets:
                buckets[code]["msa"].append(item)

    pics: list[dict] = []
    for code in sorted(buckets, key=lambda c: (c == "", c.lower())):
        groups = buckets[code]
        for g in GROUPS:
            groups[g].sort(key=lambda it: (it.get("daysLeft") is None, it.get("daysLeft") or 0))
        u = users.get(code.lower(), {})
        counts = {g: len(groups[g]) for g in GROUPS}
        pics.append({"pic": code, "name": u.get("name") or ("Chưa phân công" if not code else code),
                     "email": u.get("email", ""), "counts": counts, **{g: groups[g] for g in GROUPS}})

    def _key(it):
        return (it.get("machineId"), it.get("year"), it.get("period"))
    totals = {g: len({_key(it) for p in pics for it in p[g]}) for g in GROUPS}   # duy nhất, không đếm trùng
    digest = {
        "generatedAt": rules.now().isoformat(timespec="seconds"),
        "asOf": today.isoformat(),
        "scope": {"pic": scope_pic, "mode": "ALL" if scope_pic is None else "PIC", "admin": is_admin},
        "source": ["MSM_MACHINE_GET_001", "MSM_MACHINE_CALIB_JUDGE_GET_001", "MSA_JUDGE_GET_001",
                   "SLM_USER_GET_001"],
        "link": DIGEST_LINK,
        "note": f"Chưa có deep-link theo từng máy — mở {DIGEST_LINK} và tìm mã máy.",
        "totals": totals,
        "picCount": len(pics),
        "pics": pics,
    }
    log("digest.build", user=client.username, pic=scope_pic, totals=totals, pics=len(pics))
    return digest


def _days_text(days: int | None) -> str:
    if days is None:
        return ""
    return f" (còn {days} ngày)" if days >= 0 else f" (trễ {abs(days)} ngày)"


def _msa_extra(item: dict) -> str:
    if not item.get("period"):
        return ""
    extra = f" — kỳ {item['period']} năm {item.get('year')}"
    if item.get("object"):
        extra += f" ({item['object']})"
    return extra


def render_markdown(digest: dict) -> str:
    """Bản tin dạng Markdown (dùng cho CLI / chat)."""
    scope = digest.get("scope", {})
    who = "toàn bộ" if scope.get("mode") == "ALL" else f"PIC {scope.get('pic')}"
    t = digest.get("totals", {})
    lines = [f"# Bản tin buổi sáng — {digest.get('asOf', '')}", "",
             f"Tạo lúc: {digest.get('generatedAt', '')} · Phạm vi: {who}", "",
             f"**Tổng:** {t.get('overdue', 0)} quá hạn · {t.get('expiringSoon', 0)} sắp đến hạn · "
             f"{t.get('inProgress', 0)} đang hiệu chuẩn · {t.get('msa', 0)} mục MSA.", ""]
    for p in digest.get("pics", []):
        head = f"## {p.get('pic') or '(chưa phân công)'} — {p.get('name')}"
        if p.get("email"):
            head += f" · {p['email']}"
        lines += [head, ""]
        for g in GROUPS:
            items = p.get(g) or []
            if not items:
                continue
            lines.append(f"### {GROUP_TITLES[g]} ({len(items)})")
            for it in items:
                lines.append(f"- **{it.get('machineId')}** {it.get('machineName') or ''}: "
                             f"hạn {it.get('currentDueDate') or '—'}{_days_text(it.get('daysLeft'))}"
                             f"{_msa_extra(it)}. → {it.get('nextStep')} · "
                             f"[Mở danh sách]({it.get('link')})")
            lines.append("")
    lines.append(f"Nguồn API: {', '.join(digest.get('source', []))}")
    lines.append(f"Lưu ý: {digest.get('note', '')}")
    return "\n".join(lines).strip() + "\n"


def render_html(digest: dict) -> str:
    """HTML email đơn giản, inline style, tiếng Việt."""
    e = lambda s: html.escape(str(s if s is not None else ""))  # noqa: E731
    scope = digest.get("scope", {})
    who = "Toàn bộ" if scope.get("mode") == "ALL" else f"PIC {scope.get('pic')}"
    t = digest.get("totals", {})
    parts = [
        '<!doctype html><html><head><meta charset="utf-8"></head>'
        '<body style="margin:0;padding:16px;background:#fff">',
        '<div style="font-family:Arial,Helvetica,sans-serif;color:#1f2d3d;max-width:720px;'
        'margin:0 auto;font-size:14px;line-height:1.45">',
        f'<h2 style="color:#0e8077;margin:0 0 4px">Bản tin buổi sáng — {e(digest.get("asOf"))}</h2>',
        f'<p style="color:#6b7a8c;margin:0 0 12px">Tạo lúc {e(digest.get("generatedAt"))} · '
        f'Phạm vi: {e(who)}</p>',
        '<p style="background:#f7f9fb;border:1px solid #e3e8ee;border-radius:8px;padding:10px;'
        f'margin:0 0 16px"><b>Tổng:</b> {t.get("overdue", 0)} quá hạn · '
        f'{t.get("expiringSoon", 0)} sắp đến hạn · {t.get("inProgress", 0)} đang hiệu chuẩn · '
        f'{t.get("msa", 0)} mục MSA.</p>',
    ]
    for p in digest.get("pics", []):
        title = e(f'{p.get("pic") or "(chưa phân công)"} — {p.get("name")}')
        if p.get("email"):
            title += f' · <span style="color:#6b7a8c;font-weight:400">{e(p["email"])}</span>'
        parts.append(f'<h3 style="color:#13a89e;margin:18px 0 6px;font-size:15px">{title}</h3>')
        for g in GROUPS:
            items = p.get(g) or []
            if not items:
                continue
            parts.append(f'<h4 style="color:#1f2d3d;margin:10px 0 4px;font-size:13px">'
                         f'{e(GROUP_TITLES[g])} ({len(items)})</h4>')
            parts.append('<table role="presentation" width="100%" cellpadding="0" cellspacing="0" '
                         'style="border-collapse:collapse;margin:0 0 10px">')
            for it in items:
                parts.append(
                    '<tr>'
                    '<td style="padding:6px 8px;border-bottom:1px solid #eef1f4;vertical-align:top;width:46%">'
                    f'<b>{e(it.get("machineId"))}</b> {e(it.get("machineName"))}<br>'
                    f'<span style="color:#6b7a8c;font-size:12px">Hạn {e(it.get("currentDueDate") or "—")}'
                    f'{e(_days_text(it.get("daysLeft")))}{e(_msa_extra(it))}</span></td>'
                    '<td style="padding:6px 8px;border-bottom:1px solid #eef1f4;vertical-align:top">'
                    f'{e(it.get("nextStep"))}</td>'
                    '<td style="padding:6px 8px;border-bottom:1px solid #eef1f4;vertical-align:top;'
                    'white-space:nowrap"><a href="' + e(it.get("link")) + '" style="color:#0e8077">Mở</a></td>'
                    '</tr>')
            parts.append('</table>')
    parts.append(f'<p style="color:#6b7a8c;font-size:12px;margin-top:16px">Nguồn API: '
                 f'{e(", ".join(digest.get("source", [])))}<br>{e(digest.get("note", ""))}</p>')
    parts.append('</div></body></html>')
    return "".join(parts)
