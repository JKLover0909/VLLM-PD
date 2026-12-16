"""Đọc chứng chỉ hiệu chuẩn (ảnh/PDF) bằng LLM vision nội bộ (Qwen3.5-9B + mmproj) → trường có cấu trúc.

Kết quả CHỈ dùng để điền sẵn `propose_*` — người dùng vẫn phải xem thẻ xác nhận. Mọi trường được
chuẩn hoá & kiểm tra bằng code (ngày hợp lệ, mã máy có thật, khớp model/serial) trước khi đưa cho LLM chính.
"""
from __future__ import annotations

import base64
import json
import re
import subprocess
import tempfile
from pathlib import Path

from . import rules
from .trace import log

PROMPT = """Đây là ảnh một giấy chứng nhận hiệu chuẩn thiết bị đo. Trích xuất CHÍNH XÁC những gì in trên giấy,
không suy đoán. Trường nào không có trên giấy → null. Trả về DUY NHẤT một JSON:
{"certificate_no": str|null, "calibration_unit": str|null (tên tổ chức hiệu chuẩn),
 "machine_id": str|null (mã quản lý / control no.), "instrument": str|null, "model": str|null, "serial": str|null,
 "calibration_date": str|null (giữ nguyên như in), "next_due_date": str|null (giữ nguyên như in),
 "result": "PASS"|"FAIL"|null, "result_text": str|null}"""

_DATE_PATTERNS = [
    (r"(\d{4})\s*年\s*(\d{1,2})\s*月\s*(\d{1,2})\s*日", (1, 2, 3)),
    (r"(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})", (1, 2, 3)),
    (r"(\d{1,2})[-/.](\d{1,2})[-/.](\d{4})", (3, 2, 1)),          # DD/MM/YYYY (chuẩn VN)
]
_MONTHS = {m: i for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct",
                                       "nov", "dec"], 1)}


def norm_date(s: str | None) -> str | None:
    """Chuỗi ngày in trên chứng chỉ → YYYY-MM-DD (hoặc None nếu không chắc)."""
    if not s:
        return None
    for pat, (yi, mi, di) in _DATE_PATTERNS:
        m = re.search(pat, s)
        if m:
            y, mo, d = int(m.group(yi)), int(m.group(mi)), int(m.group(di))
            if 1 <= mo <= 12 and 1 <= d <= 31:
                return f"{y:04d}-{mo:02d}-{d:02d}"
    m = re.search(r"([A-Za-z]{3})[a-z]*\.?\s+(\d{1,2}),?\s+(\d{4})", s)
    if m and m.group(1).lower() in _MONTHS:
        return f"{int(m.group(3)):04d}-{_MONTHS[m.group(1).lower()]:02d}-{int(m.group(2)):02d}"
    return None


def to_images(data: bytes, mime: str, name: str) -> list[bytes]:
    """PDF → PNG trang 1–2 (pdftoppm); ảnh giữ nguyên."""
    if mime == "application/pdf" or name.lower().endswith(".pdf"):
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "in.pdf"
            src.write_bytes(data)
            subprocess.run(["pdftoppm", "-r", "110", "-png", "-f", "1", "-l", "2", str(src), str(Path(td) / "p")],
                           check=True, timeout=60, capture_output=True)
            return [p.read_bytes() for p in sorted(Path(td).glob("p*.png"))]
    return [data]


def _json_from(text: str) -> dict:
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        raise ValueError("LLM không trả JSON")
    return json.loads(m.group(0))


def extract_certificate(llm, data: bytes, mime: str, name: str) -> dict:
    imgs = to_images(data, mime, name)
    content = [{"type": "text", "text": PROMPT}] + [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(b).decode()}}
        for b in imgs[:2]]
    msg = llm.chat([{"role": "user", "content": content}])
    raw = _json_from(msg.get("content") or "")
    out = {k: raw.get(k) for k in ("certificate_no", "calibration_unit", "machine_id", "instrument", "model",
                                    "serial", "result", "result_text")}
    out["calibration_date_raw"], out["next_due_date_raw"] = raw.get("calibration_date"), raw.get("next_due_date")
    out["calibration_date"] = norm_date(raw.get("calibration_date"))
    out["next_due_date"] = norm_date(raw.get("next_due_date"))
    if out.get("result") not in ("PASS", "FAIL"):
        out["result"] = None
    log("extract.certificate", file=name, pages=len(imgs), fields=out)
    return out


def cross_check(fields: dict, machine: dict | None) -> list[str]:
    """Đối chiếu chứng chỉ ↔ dữ liệu máy trong MSM. Trả danh sách cảnh báo (rỗng = khớp)."""
    warn = []
    if not machine:
        return ["Không tìm thấy thiết bị tương ứng trong MSM"]
    for f, k in (("model", "model"), ("serial", "serialNumber")):
        a, b = (fields.get(f) or "").strip().lower(), (machine.get(k) or "").strip().lower()
        if a and b and a != b:
            warn.append(f"{f} trên chứng chỉ '{fields.get(f)}' ≠ MSM '{machine.get(k)}'")
    cd = fields.get("calibration_date")
    if cd and cd > rules.now().strftime("%Y-%m-%d"):
        warn.append(f"Ngày hiệu chuẩn {cd} ở tương lai")
    if not cd:
        warn.append("Không đọc chắc được ngày hiệu chuẩn — cần người dùng nhập")
    return warn
