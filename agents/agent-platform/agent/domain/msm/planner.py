"""MSM planner declaration: gate, read/write vocabularies and target resolution."""
from __future__ import annotations

import re

from agent_core.planning.spec import PlannerSpec

from . import forms, workflows

_CJK = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff]")
_BOUNDARY = re.compile(r"[?!.\n]")


def _has_word(text: str, word: str) -> bool:
    if _CJK.search(word):
        return word in text
    return bool(re.search(r"(?<!\w)" + re.escape(word) + r"(?!\w)", text))


def _starts_word(text: str, word: str) -> bool:
    if _CJK.search(word):
        return text.startswith(word)
    return bool(re.match(re.escape(word) + r"(?!\w)", text))


def gate(text: str) -> bool:
    """Fire on compound write requests (design R8).

    A write word plus a conjunction, or a write word starting a new clause after
    ``?``, ``!``, ``.`` or a newline. A message with no write word never fires,
    and a single write-only message at the start keeps today's flow.
    """
    t = str(text or "")
    lower = t.lower()
    if not any(_has_word(lower, w) for w in workflows._WRITE):
        return False
    if any(_has_word(lower, w) for w in workflows._CONJUNCTION):
        return True
    segments = [t[m.end():].lstrip() for m in _BOUNDARY.finditer(t)]
    return any(_starts_word(seg.lower(), w) for seg in segments for w in workflows._WRITE)


def _resolve_target(target: str, read_results: list[dict]) -> str | None:
    ids: list[str] = []
    for r in read_results:
        out = r.get("out")
        if not isinstance(out, dict):
            continue
        machines = out.get("machines")
        if isinstance(machines, list):
            ids.extend(str(m["machineId"]) for m in machines if isinstance(m, dict) and m.get("machineId"))
        machine = out.get("machine")
        if isinstance(machine, dict) and machine.get("machineId"):
            ids.append(str(machine["machineId"]))
    unique = list(dict.fromkeys(ids))
    if len(unique) == 1:
        return unique[0]
    if "gấp nhất" in target and unique:   # results sorted by daysLeft (`read.py:90`)
        return unique[0]
    return None


_HINT = (
    "Truy vấn dữ liệu bằng read tool: search_machines cho danh sách máy, máy quá hạn "
    "hoặc sắp đến hạn, máy theo bộ phận và người phụ trách; get_machine_detail chỉ khi "
    "hỏi chi tiết một máy đã nêu mã; get_calibration_plan cho 'kế hoạch hiệu chuẩn'; "
    "get_msa_plan cho kết quả/kế hoạch MSA; get_overview cho tổng quan thiết bị đo; "
    "get_daily_digest cho tóm tắt việc cần làm; get_alert_recipients cho người nhận "
    "email cảnh báo; find_person cho 'ai phụ trách', 'người quản lý', 'PIC' hoặc khi cần tìm "
    "người trước khi cập nhật PIC (không dùng get_machine_detail cho câu chỉ hỏi người); "
    "get_urgent_actions chỉ khi nói việc "
    "khẩn cấp/xử lý ngay. Ghi bằng write kind (đều là phiếu đề xuất, chưa ghi dữ liệu): "
    "record_calibration cho ghi/nhập kết quả hiệu chuẩn; judge cho phán định; "
    "change_status cho đổi trạng thái hoặc kích hoạt lại máy; update_machine cho sửa "
    "thông tin máy như tên, PIC, model; create_machine cho thêm máy; msa_period cho "
    "ghi kết quả MSA. Các trường chi tiết của CÙNG MỘT thao tác (trạng thái, chu kỳ, hạn hiệu "
    "chuẩn, PIC) thuộc về MỘT part ghi duy nhất — chỉ tạo nhiều part ghi khi người dùng yêu cầu "
    "nhiều thao tác ghi thật sự khác nhau. Không thêm part trùng lặp hoặc nằm ngoài yêu cầu."
)

SPEC = PlannerSpec(
    read_tools=workflows.READ_WHITELIST,
    write_kinds=frozenset(forms.FORM_KINDS),
    gate=gate,
    domain_hint=_HINT,
    resolve_target=_resolve_target,
)
