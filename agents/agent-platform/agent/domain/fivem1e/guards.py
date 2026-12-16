"""Guards that keep the 5M1E Agent grounded in tool data."""
from __future__ import annotations

import re
import unicodedata

from .reports import fold

_REPORT_ID = re.compile(r"PCB_5M1E_\d{8}_\d{4}", re.I)

_DATA_WORDS = (
    "bao cao",
    "ma bao cao",
    "ma quan ly",
    "quan ly",
    "buoc",
    "tien do",
    "drbfm",
    "khach hang",
    "danh sach",
    "tim",
    "tra cuu",
    "chi tiet",
    "bao nhieu",
    "thoi gian",
    "moc thoi gian",
    "tuong tu",
    "bo phan",
    "phong ban",
    "loai thay doi",
    "change type",
    "danh muc",
)

_DATA_RE = re.compile(r"\b(?:" + "|".join(re.escape(w) for w in _DATA_WORDS) + r")\b")
# Folded "dem"/"hang" also spell "đêm" (night) and "hàng" (goods): match the marked forms,
# or the unaccented spellings as typed ("dem", "hang"); "đêm", "hàng", "tháng" never match them.
_MARKED = re.compile(r"(?<!\w)(?:đếm|hạng)(?!\w)")
_PLAIN = re.compile(r"\b(?:dem|hang)\b")


def report_id(text: str) -> str | None:
    match = _REPORT_ID.search(text or "")
    return match.group(0) if match else None


def report_ids(text: str) -> list[str]:
    return _REPORT_ID.findall(text or "")


def asks_for_codes(text: str) -> bool:
    folded = fold(text)
    markers = (
        "ma bo phan",
        "ma loai thay doi",
        "ma change type",
        "ma cua bo phan",
        "ma cua loai",
        "code bo phan",
        "code loai thay doi",
    )
    return any(marker in folded for marker in markers)


def preferred_report_tool(text: str) -> str:
    """Deterministic tool for a question that already contains a report id."""
    folded = fold(text)
    if asks_for_codes(text):
        return "get_report_codes"
    if "tuong tu" in folded:
        return "find_similar_report"
    if any(
        marker in folded
        for marker in (
            "moc thoi gian",
            "ngay phat hanh",
            "ngay hop",
            "ngay gui",
            "ngay duyet",
            "ngay go",
        )
    ):
        return "get_report_timeline"
    return "get_report_detail"


def needs_data(text: str) -> bool:
    """True when the question asks for report data and must use a tool (whole words only)."""
    if _REPORT_ID.search(text or ""):
        return True
    folded = fold(text)
    if _DATA_RE.search(folded):
        return True
    lowered = unicodedata.normalize("NFC", str(text or "").casefold()).strip()
    if _MARKED.search(lowered):
        return True
    return bool(_PLAIN.search(lowered))


def blank_nudge_text() -> str:
    return (
        "[HỆ THỐNG] Bạn chưa viết câu trả lời. Dựa vào kết quả tool ở trên, "
        "trả lời câu hỏi của người dùng; không gọi lại tool đã có kết quả."
    )


def nudge_text() -> str:
    return (
        "[HỆ THỐNG] Bạn chưa gọi tool nào. Mọi dữ liệu báo cáo 5M1E chỉ có qua tool: "
        "search_reports, get_report_detail, get_report_timeline, list_reports, "
        "list_reports_by_step, count_reports, find_similar_report, search_guide, "
        "lookup_department, lookup_change_type, search_by_field, explain_field, "
        "get_division_workload, get_stale_reports, get_bottleneck_steps, get_step_info, "
        "get_volume_trend. Không trả lời bằng kiến thức tự suy đoán."
    )


DATA_CLAIM = re.compile(
    r"pcb_5m1e_\d{8}_\d{4}"
    r"|\b[a-z]{2}-[a-z]\d{2}-\d{4}-\d{2}\b"
    r"|\b\d+\s+bao\s+cao\b"
    r"|\bbuoc\s+(?:so\s+)?\d{1,2}\b"
    r"|khong\s+(?:co|tim\s+thay)\s+bao\s+cao"
    r"|\btong\s+so(?:\s+bao\s+cao)?\s*:?\s*\d+"
    r"|\bhang\s+[ab]\s*:?\s*\d+"
    r"|^\s*\|(?![^|\n]*(?:pcb_5m1e_|\b[a-z]{2}-[a-z]\d{2}-\d{4}))\s*[^|\n]{1,40}?\s*\|[*\s]*\d+[*\s]*\|",
    re.M,
)
AGGREGATE_CLAIM = re.compile(
    r"\btong\s+so(?:\s+bao\s+cao)?\s*:?\s*\d+"
    r"|\bhang\s+[ab]\s*:?\s*\d+"
    r"|\b\d+\s+bao\s+cao\b"
    r"|^\s*\|(?![^|\n]*(?:pcb_5m1e_|\b[a-z]{2}-[a-z]\d{2}-\d{4}))\s*[^|\n]{1,40}?\s*\|[*\s]*\d+[*\s]*\|",
    re.M,
)
# On a follow-up ask the model may name the candidate count ("Có 2 báo cáo phù hợp"); only totals
# and table rows count as invented aggregates there.
FOLLOWUP_CLAIM = re.compile(
    r"\btong\s+so(?:\s+bao\s+cao)?\s*:?\s*\d+"
    r"|^\s*\|(?![^|\n]*(?:pcb_5m1e_|\b[a-z]{2}-[a-z]\d{2}-\d{4}))\s*[^|\n]{1,40}?\s*\|[*\s]*\d+[*\s]*\|",
    re.M,
)
LAZY_REFUSAL = re.compile(
    r"(?:vui\s+long|hay|ban)\s+(?:cung\s+cap|cho\s+(?:toi\s+)?biet|nhap|gui)\s+(?:(?:ma|so|ten)\s+)?(?:bao\s+cao|quan\s+ly)"
    r"|khong\s+(?:the|co\s+quyen)\s+(?:truy\s+cap|tra\s+cuu|xem)\s+(?:du\s+lieu\s+)?(?:bao\s+cao|5m1e)"
    r"|khong\s+co\s+du\s+lieu\s+(?:ve\s+)?(?:bao\s+cao|5m1e)"
)
# D18: the whole answer is one clause "Chưa có thông tin[ về ...]" with at most one step reference.
NO_INFO = re.compile(r"^chua co thong tin(?:\s+ve\s+[^,;.|\n]*)?\.?$")
_STEP_REF = re.compile(r"\bbuoc\s+(?:so\s+)?\d{1,2}\b")


def no_info_reply(folded_answer: str) -> bool:
    """A single-clause "Chưa có thông tin ..." reply; its only data-like part may be one step reference."""
    text = folded_answer.strip()
    if not NO_INFO.match(text) or LAZY_REFUSAL.search(text) or len(_STEP_REF.findall(text)) > 1:
        return False
    return not DATA_CLAIM.search(_STEP_REF.sub("buoc", text))


FALLBACK_NO_DATA = (
    "Tôi chưa tra cứu được dữ liệu cho câu hỏi này nên không đưa ra số liệu. "
    "Bạn hỏi lại kèm mã báo cáo, mã quản lý hoặc điều kiện lọc (hạng, bước, bộ phận) nhé."
)

# A real Markdown table: a pipe row directly followed by a separator line. Raw text, not folded.
MD_TABLE = re.compile(
    r"^[^\n]*\|[^\n]*\n\s*\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)+\|?\s*$", re.M)
CONDENSE_MIN_IDS = 5


def condense_needed(answer: str, view_ids: frozenset[str]) -> bool:
    """MD_TABLE matches, or >= CONDENSE_MIN_IDS distinct report ids (report_ids(), upper-cased) that
    are in view_ids. A lone pipe row without a separator ("| Hạng A | 2 |") never counts. Length
    never counts."""
    if MD_TABLE.search(answer or ""):
        return True
    ids = {i.upper() for i in report_ids(answer or "")}
    return len(ids & set(view_ids)) >= CONDENSE_MIN_IDS


def guard_action(
    question: str,
    answer: str,
    *,
    tools_ran: bool,
    retried: bool,
    followup_ask: bool = False,
    known_ids: frozenset[str] = frozenset(),
    condense_ok: bool = False,
    view_ids: frozenset[str] = frozenset(),
) -> str:
    """Decide the next step after the LLM answered: pass/condense/force_tool/nudge/fallback."""
    if not (answer or "").strip():
        return "fallback" if retried or followup_ask else "nudge"
    if tools_ran:
        return "condense" if condense_ok and condense_needed(answer, view_ids) else "pass"
    folded_answer = fold(answer)
    answer_ids = report_ids(folded_answer)
    if followup_ask:
        unknown = [i for i in answer_ids if i.upper() not in known_ids]
        return "fallback" if unknown or FOLLOWUP_CLAIM.search(folded_answer) else "pass"
    if (
        not report_id(question)
        and answer_ids
        and all(i.upper() in known_ids for i in answer_ids)
        and not AGGREGATE_CLAIM.search(folded_answer)
    ):
        return "pass"
    if retried:
        if no_info_reply(folded_answer):
            return "pass"
        if DATA_CLAIM.search(folded_answer) or LAZY_REFUSAL.search(folded_answer):
            return "fallback"
        return "pass"
    if report_id(question):
        return "force_tool"
    if (
        needs_data(question)
        or DATA_CLAIM.search(folded_answer)
        or LAZY_REFUSAL.search(folded_answer)
    ):
        return "nudge"
    return "pass"
