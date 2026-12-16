"""Hàm dựng nội dung Markdown cho trang Chainlit.

Module này KHÔNG import chainlit để unit test chạy được không cần UI runtime.
"""
from __future__ import annotations

import datetime as dt
import json
import re
import unicodedata

import deps
from domain.msm.client import MsmApiError, MsmAuthError
from domain.msm.insight import export
from domain.msm.streaming import step_label

TRIAL_BANNER = "**MÔI TRƯỜNG THỬ NGHIỆM — DB test**"
MAX_ARG_CHARS = 200


def _clip(text: str, limit: int = MAX_ARG_CHARS) -> str:
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _expiry_text(expires_at: str) -> str:
    try:
        when = dt.datetime.fromisoformat(str(expires_at))
    except (TypeError, ValueError):
        return "Hết hạn lúc —"
    return f"Hết hạn lúc {when:%H:%M} ngày {when:%d/%m}"


def card_markdown(preview: dict) -> str:
    """Thẻ xác nhận: tóm tắt + chi tiết thao tác thu gọn + hạn + băng môi trường thử."""
    preview = preview or {}
    lines = [TRIAL_BANNER, "", "### Cần bạn xác nhận thao tác ghi", ""]
    if preview.get("summary"):
        lines += [f"**Tóm tắt:** {preview['summary']}", ""]
    chain = preview.get("api_chain") or []
    if chain:
        whys = [s.split(" — ", 1)[-1] for s in chain]
        lines.append("**Chi tiết thao tác:**")
        lines += [f"{i}. {w}" for i, w in enumerate(whys, 1)]
        lines.append("")
    lines.append(f"**{_expiry_text(preview.get('expires_at'))}** — sau đó thẻ không dùng được nữa.")
    lines.append("")
    lines.append("Agent **chưa ghi gì** cho tới khi bạn bấm Xác nhận.")
    return "\n".join(lines)


def steps_from_tool_calls(tool_calls: list[dict] | None) -> list[dict]:
    """Bước tool để vẽ `cl.Step`: nhãn tiếng Việt (streaming.step_label), args rút gọn, lỗi."""
    out = []
    for call in tool_calls or []:
        args = call.get("args") or {}
        try:
            rendered = json.dumps(args, ensure_ascii=False, default=str)
        except (TypeError, ValueError):
            rendered = str(args)
        out.append({"name": step_label(str(call.get("tool") or "tool")),
                    "args": _clip(rendered),
                    "error": call.get("error")})
    return out


def starters() -> list[tuple[str, str]]:
    """Nút mở đầu: bản tin (gọi /bantin, không qua LLM) + 6 câu hỏi gợi ý (R8)."""
    return [
        ("Bản tin hôm nay", "/bantin"),
        ("Tổng quan hôm nay", "Tổng quan tình trạng thiết bị hôm nay?"),
        ("Máy quá hạn", "Những máy nào đang quá hạn hiệu chuẩn?"),
        ("Sắp đến hạn 30 ngày", "Những máy nào sắp đến hạn hiệu chuẩn trong 30 ngày tới?"),
        ("Kế hoạch tháng này", "Kế hoạch hiệu chuẩn tháng này gồm những máy nào?"),
        ("Quy trình phán định không đạt",
         "Quy trình phán định khi kết quả hiệu chuẩn không đạt là gì?"),
        ("Kiểm tra quyền của tôi", "Tài khoản của tôi có quyền ghi dữ liệu không?"),
    ]


def _step_line(index: int, step: dict) -> str:
    text = step.get("why") or "Bước thực hiện"
    status = "OK" if step.get("ok") else "FAIL"
    return f"{index}. {text} — {status}"


def _date_text(value) -> str:
    """YYYY-MM-DD → DD/MM/YYYY; giá trị lạ giữ nguyên."""
    if value in (None, ""):
        return ""
    try:
        return dt.date.fromisoformat(str(value)[:10]).strftime("%d/%m/%Y")
    except ValueError:
        return str(value)


def _verification_rows(verification: dict) -> list[tuple[str, str]]:
    """Chỉ các trường người dùng cần đọc lại; khoá lạ bị bỏ qua (không in JSON)."""
    rows: list[tuple[str, str]] = []
    machine = verification.get("machine") or {}
    for key, label in (("machineId", "Mã máy"), ("machineName", "Tên"),
                       ("displayStatus", "Trạng thái hiển thị"),
                       ("currentDueDate", "Hạn hiện tại"), ("status", "Trạng thái máy")):
        value = machine.get(key)
        if value in (None, ""):
            continue
        rows.append((label, _date_text(value) if key == "currentDueDate" else str(value)))
    open_row = verification.get("openRow") or {}
    for key, label in (("nextCalibrationHistory", "Hạn chu kỳ mở"),
                       ("calibrationUnit", "Đơn vị HC"), ("calibrationDate", "Ngày HC")):
        value = open_row.get(key)
        if value in (None, ""):
            continue
        rows.append((label, _date_text(value) if key != "calibrationUnit" else str(value)))
    return rows


def _verification_markdown(verification: dict) -> list[str]:
    lines: list[str] = []
    rows = _verification_rows(verification)
    if rows:
        lines += ["", "**Đọc lại từ MSM:**", "", "| Trường | Giá trị |", "| --- | --- |"]
        lines += [f"| {label} | {value.replace('|', '/')} |" for label, value in rows]
    if verification.get("ok"):
        lines += ["", "Dữ liệu đọc lại khớp"]
    else:
        lines += ["", "Dữ liệu đọc lại KHÔNG khớp — kiểm tra trên web MSM"]
    return lines


def result_markdown(result: dict) -> str:
    """Kết quả xác nhận/huỷ: thành công, bước, kiểm chứng, hoặc câu lỗi tiếng Việt."""
    result = result or {}
    error = result.get("error")

    if error == "EXPIRED":
        return "**Thẻ đã hết hạn** — không có gì được ghi. Hãy yêu cầu lại thao tác nếu vẫn cần."
    if error == "CHANGED":
        text = "**Dữ liệu đã thay đổi kể từ lúc soạn nên chưa ghi gì.** Thẻ mới ở dưới để bạn xác nhận lại."
        pending = result.get("pending") or {}
        if pending.get("summary"):
            text += f"\n\n**Thẻ mới:** {pending['summary']}"
        return text
    if error == "STALE":
        return ("**Chưa ghi gì:** dữ liệu không còn hợp lệ. "
                + str(result.get("message") or "Hãy yêu cầu lại thao tác."))
    if error == "API":
        return ("**Hệ thống MSM lỗi tạm thời — chưa ghi gì.** Thẻ vẫn còn để bấm lại. "
                + str(result.get("message") or "")).strip()

    lines: list[str] = []
    if result.get("ok"):
        lines.append("**Đã thực hiện thành công.**")
    else:
        where = f" ở bước {result.get('failed_step')}" if result.get("failed_step") else ""
        detail = f" ({error})" if error else ""
        lines.append(f"**Thao tác thất bại{where}{detail}.**")
    steps = result.get("steps") or []
    if steps:
        lines += ["", "**Các bước:**"] + [_step_line(i, s) for i, s in enumerate(steps, 1)]
    verification = result.get("verification") or {}
    if verification:
        lines += _verification_markdown(verification)
    message = result.get("message")
    if message and not result.get("ok"):
        lines += ["", str(message)]
    return "\n".join(lines)


def validate_upload(name: str, mime: str | None, size: int) -> str | None:
    """None = hợp lệ; ngược lại trả câu lỗi tiếng Việt (loại file / dung lượng)."""
    if not deps.valid_upload_type(name, mime):
        return "Chỉ nhận chứng chỉ PDF / PNG / JPG / WEBP. File này không được gửi đi."
    if size > deps.MAX_UPLOAD:
        return (f"File quá lớn ({size / 1024 / 1024:.1f} MB). "
                f"Tối đa 20 MB — file chưa được gửi đi.")
    return None


_ERR_SESSION = "Phiên MSM đã hết hạn. Vui lòng đăng xuất rồi đăng nhập lại."
_ERR_NOT_FOUND = "Không tìm thấy dữ liệu trên MSM (404). Hãy kiểm tra lại mã máy/tên đăng nhập."
_ERR_SYSTEM = "Hệ thống MSM lỗi tạm thời. Vui lòng thử lại sau ít phút."


def msm_error_text(exc: Exception) -> str:
    """Câu lỗi tiếng Việt theo nhóm mã HTTP.

    `MsmApiError` không có thuộc tính mã — tách từ chuỗi bằng `HTTP (\\d{3})`.
    `MsmAuthError` (lớp con) luôn thuộc nhóm phiên; không có mã → nhóm hệ thống.
    """
    if isinstance(exc, MsmAuthError):
        return _ERR_SESSION
    match = re.search(r"HTTP (\d{3})", str(exc))
    code = int(match.group(1)) if match else None
    if code == 401:
        return _ERR_SESSION
    if code == 404:
        return _ERR_NOT_FOUND
    if code is not None and 400 <= code <= 422:
        return f"MSM từ chối dữ liệu gửi đi (HTTP {code}). Hãy kiểm tra lại giá trị rồi thử lại."
    return _ERR_SYSTEM      # 5xx, mã lạ / không có mã


def next_suggestions(out: dict | None) -> list[tuple[str, str]]:
    """Tối đa 3 nút gợi ý (nhãn, tin nhắn gửi lại) sau một lượt trả lời.

    Luật: có thẻ chờ → không gợi ý; có clarify mã máy → tối đa 3 nút chọn máy;
    có `get_machine_detail(m)` → nhập hiệu chuẩn / xem lịch sử máy m;
    có `search_machines` quá hạn → việc kẹt / so sánh bộ phận; còn lại → bản tin.
    """
    out = out or {}
    if out.get("pending"):
        return []
    for cl in out.get("clarify") or []:
        if isinstance(cl, dict) and cl.get("field") == "machine_id" and cl.get("options"):
            return [(str(opt), f"Ý tôi là máy {opt}") for opt in cl["options"][:3]]
    calls = out.get("tool_calls") or []
    for call in calls:
        if call.get("tool") == "get_machine_detail":
            m = str((call.get("args") or {}).get("machine_id") or "máy này")
            return [(f"Nhập hiệu chuẩn cho {m}", f"Nhập hiệu chuẩn cho {m}"),
                    (f"Xem lịch sử {m}", f"Xem lịch sử {m}")]
    for call in calls:
        if (call.get("tool") == "search_machines"
                and (call.get("args") or {}).get("display_status") == "Overdue"):
            return [("Việc bị kẹt", "có việc gì bị kẹt không"),
                    ("So sánh theo bộ phận", "so sánh các bộ phận")]
    return [("Bản tin hôm nay", "/bantin")]

STATUS_TEXT = {"plan": "Đang phân tích câu hỏi", "queued": "Đang xếp hàng chờ LLM",
               "llm_wait": "Đang suy nghĩ"}
STEP_ERROR = {"VALIDATION": "Thiếu hoặc sai dữ liệu", "FORBIDDEN": "Không có quyền",
              "API": "Lỗi hệ thống MSM", "NOT_FOUND": "Không tìm thấy",
              "DUPLICATE": "Bỏ qua (đã gọi)", "BAD_ARGS": "Tham số không hợp lệ"}
INCOMPLETE = "(Câu trả lời chưa xong — kết nối bị ngắt. Vui lòng hỏi lại.)"
STOPPED = "Đã dừng theo yêu cầu. Không có gì được ghi."

def view_markdown(view: dict) -> str:
    title = str(view.get("title") or "")
    rows = view.get("rows") or []
    if not rows:
        return f"**{title}**\n\nKhông có dòng nào."

    def cell(value) -> str:
        return ("" if value is None else str(value)).replace("|", r"\|").replace("\n", " ")

    columns = view.get("columns") or []
    lines = [f"**{title}**", "", "| " + " | ".join(map(cell, columns)) + " |",
             "|" + "|".join("---" for _ in columns) + "|"]
    lines.extend("| " + " | ".join(map(cell, row)) + " |" for row in rows)
    total = view.get("total", len(rows))
    if total > len(rows):
        suffix = " — tải CSV để xem đủ." if view.get("export_id") else "."
        lines.extend(["", f"Hiển thị {len(rows)}/{total} dòng{suffix}"])
    return "\n".join(lines)

def view_csv(view: dict) -> tuple[str, str] | None:
    path = export.path_for(view.get("export_id"))
    if path is None:
        return None
    slug = unicodedata.normalize("NFD", str(view.get("title") or ""))
    slug = "".join(c for c in slug if unicodedata.category(c) != "Mn").replace("đ", "d").replace("Đ", "d").lower()
    slug = re.sub(r"[^a-z0-9]+", "-", slug).strip("-") or "bang"
    return f"{slug}.csv", str(path)

def stream_error_text(event: dict) -> str:
    code = event.get("code")
    if code == "CANCELLED":
        return STOPPED
    if code == "LLM_BUSY":
        return "Hệ thống đang bận (LLM quá tải). Vui lòng thử lại sau ít giây."
    if code == "MSM_AUTH":
        return "Phiên MSM đã hết hạn. Vui lòng đăng xuất rồi đăng nhập lại."
    if code == "MSM_API":
        return msm_error_text(MsmApiError(event.get("message") or ""))
    return "Lỗi hệ thống, vui lòng thử lại."
