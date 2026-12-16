"""Shared dynamic tool selection logic for Graph and Agent engines."""
from __future__ import annotations

import re
from typing import Sequence

from agent_core.retrieval.tool_retriever import ToolRetriever

from . import registry, ui

WRITE_INTENT_RE = re.compile(
    r"(thêm|tạo|nhập|phán định|chuyển|lưu trữ|khôi phục|kích hoạt|sửa|đổi|ghi|soạn|cập nhật|xóa|lập)|(?<!\w)(?:đặt|gán)(?!\w)",
    re.IGNORECASE,
)

_RETRIEVER: ToolRetriever | None = None


def get_tool_retriever() -> ToolRetriever:
    global _RETRIEVER
    if _RETRIEVER is None:
        # 018: tool bảng/menu chỉ do intent ép chọn; để ngoài kho BM25 để không đổi điểm của tool khác
        _RETRIEVER = ToolRetriever([s for s in registry.schemas() if s["function"]["name"] not in ui.INTENT_ONLY_TOOLS])
    return _RETRIEVER


SYNONYM_MAP = {
    "đổi": "sửa thay đổi cập nhật update",
    "thay đổi": "sửa đổi cập nhật update",
    "cập nhật": "sửa đổi update",
    "hỏng": "trạng thái status broken",
    "kích hoạt": "activate trạng thái",
    "lưu trữ": "archive kho",
    "xóa": "archive",
    "trễ hạn": "quá hạn overdue search_machines display status",
    "sửa máy": "sửa thông tin thiết bị propose_update_machine prepare_form",
    "cập nhật máy": "sửa thông tin thiết bị propose_update_machine prepare_form",
    "bắt đầu hiệu chuẩn": "nhập hiệu chuẩn propose_record_calibration prepare_form",
    "phán định máy": "phán định kết quả propose_judge prepare_form",
    "nhập hiệu chuẩn": "ghi nhận kết quả hiệu chuẩn propose_record_calibration",
    "ghi hiệu chuẩn": "ghi nhận kết quả hiệu chuẩn propose_record_calibration",
    "phán định": "phán định kết quả propose_judge",
    "lập kế hoạch": "lập kế hoạch msa propose_msa_period get_calibration_plan",
    "kế hoạch msa": "msa propose_msa_period get_msa_plan",
    "người phụ trách": "pic sửa thông tin thiết bị propose_update_machine",
    "người hiệu chuẩn": "calibrator sửa thông tin thiết bị propose_update_machine",
    "đặt người": "sửa đổi cập nhật propose_update_machine",
}

_STUCK_WORDS = ("kẹt", "ùn ứ", "tồn đọng", "bị treo", "chưa xử lý xong")
_OVERDUE_WORDS = ("quá hạn", "trễ hạn", "overdue")
SUMMARY_QUERY_RE = re.compile(r"tóm\s+tắt\s+(?:trang|màn\s+hình|tình\s+hình|thiết\s+bị)", re.I)
NAV_INTENT_RE = re.compile(r"^(?:mở|vào|chuyển\s+đến|xem\s+màn\s+hình|đi\s+tới)\b", re.I)

# Trang con gắn máy thắng `linked`; các hàng còn lại thua `linked` (017 D4).
_NAV_SUB_PAGE_ROWS = (
    (("lịch sử",), "machine_history"),
    (("hiệu chuẩn máy", "hiệu chuẩn của máy", "calibration"), "machine_calibration"),
    (("chi tiết msa", "chi tiết máy msa"), "msa_machine_detail"),
    (("kế hoạch msa", "msa plan"), "msa_plan_detail"),
)

_NAV_ROWS = (
    (("lưu trữ msa", "archive msa"), "msa_machine_archive"),
    (("máy msa", "thiết bị msa", "danh sách msa"), "msa_machine_list"),
    (("sơ đồ", "dẫn chuẩn", "trace"), "calib_trace_diagram"),
    (("kế hoạch msa", "msa plan"), "msa_plan"),
    (("kế hoạch hiệu chuẩn", "plan"), "plan"),
    (("quản lý người dùng", "danh sách người dùng", "user management"), "system_management"),
    (("lưu trữ", "archive"), "machine_archive"),
    (("danh sách máy", "danh sách thiết bị", "machine list", "danh sách"), "machine_list"),
    (("trang chủ", "home"), "home"),
)


def resolve_nav_target(text: str, linked: Sequence[str] | None = None) -> tuple[str, str | None] | None:
    low = text.lower()

    def has(keywords) -> bool:
        # Từ khóa ASCII ngắn (plan, home, trace) phải khớp nguyên từ: "homework" không phải "home".
        return any((re.search(rf"(?<![\w]){re.escape(k)}(?![\w])", low) if k.isascii() else k in low)
                   for k in keywords)

    if linked:
        for keywords, target in _NAV_SUB_PAGE_ROWS:
            if has(keywords):
                return target, linked[0]
        return "machine_detail", linked[0]
    for keywords, target in _NAV_ROWS:
        if has(keywords):
            return target, None
    return None


def _is_stuck(text: str) -> bool:
    return any(w in text for w in _STUCK_WORDS) or ("đang trễ" in text and "trễ hạn" not in text)


def _is_create_intent(text: str) -> bool:
    """Lazy import: `guards` imports the `tools` package, so a module-level import would cycle."""
    from ..guards import is_create_intent

    return is_create_intent(text)


def _prune_wrong_intent(text: str, allowed: list[str]) -> list[str]:
    """Hỏi máy quá hạn / trễ hạn hiệu chuẩn là danh sách máy, không phải việc kẹt (P1 07/11).

    `get_stuck_items` tự ghi "KHÔNG dùng cho câu hỏi danh sách máy quá hạn / trễ hạn hiệu chuẩn"
    nhưng BM25 vẫn khớp các từ đó trong mô tả khiến model 9B chọn nhầm tool.
    """
    t = text.lower()
    if any(w in t for w in _OVERDUE_WORDS) and not _is_stuck(t):
        return [n for n in allowed if n != "get_stuck_items"]
    return allowed


def expand_query(text: str) -> str:
    expanded = text
    lower = text.lower()
    for word, syns in SYNONYM_MAP.items():
        if word in lower:
            expanded += f" {syns}"
    return expanded


def select_tools(text: str, tb=None, tools_mode: str = "all",
                 linked: Sequence[str] | None = None,
                 targets: Sequence[str] | None = None,
                 pending_ids: Sequence[str] | None = None,
                 page: str | None = None,
                 carried_intent: str = "",
                 user_text: str | None = None) -> list[str]:
    """Select a focused subset of tools matching user query and turn state."""
    from ..guards import strip_screen_prefix   # lazy: guards imports the tools package

    text = strip_screen_prefix(text)           # 017: prefix [Màn hình hiện tại: …] không được đổi quyết định
    ui_text = user_text if user_text is not None else text
    # Anchors always included
    mandatory = {"search_machines", "search_docs"}
    if linked or targets:
        mandatory.add("get_machine_detail")

    # 011: "tóm tắt trang/tình hình" — có máy đang mở thì tóm tắt máy, không thì tóm tắt trang danh sách
    if SUMMARY_QUERY_RE.search(text):
        if linked or targets:
            mandatory.add("get_machine_detail")
        elif page in ("msm-machine", "msm-machine-list"):
            mandatory.add("get_overview")

    # 012: Navigation intent ("mở sơ đồ...", "vào kế hoạch...")
    if NAV_INTENT_RE.search(text.strip()):
        mandatory.add("navigate_page")

    # 017: hành động widget theo câu người dùng, không dựa vào model
    lang = ui.language_intent(ui_text)
    hist = ui.history_intent(ui_text)
    table = ui.table_intent(ui_text)
    menu = ui.menu_intent(ui_text)
    point = ui.point_intent(ui_text)
    noti = ui.notifications_intent(ui_text)
    msearch = ui.menu_search_intent(ui_text)
    logout = ui.logout_intent(ui_text)
    mread = ui.mark_read_intent(ui_text)
    if lang:
        mandatory.add("switch_language")
    if hist:
        mandatory.add("browser_history")
    if table:
        mandatory.add("table_action")
    if menu:
        mandatory.add("menu_action")
    if point:
        mandatory.add("point_element")
    if noti:
        mandatory.add("notifications_panel")
    if msearch:
        mandatory.add("menu_search")
    if logout:
        mandatory.add("logout_site")
    if mread:
        mandatory.add("mark_notifications_read")

    # Detect write intent ("đổi ngôn ngữ" có động từ "đổi" nhưng không phải thao tác ghi)
    lang_switch = bool(lang or hist or table or menu or point or noti or msearch or logout or mread or ui.LANGUAGE_SWITCH_RE.search(ui_text))
    has_write = bool(pending_ids) or (not lang_switch and bool(
        WRITE_INTENT_RE.search(text) or WRITE_INTENT_RE.search(carried_intent or "")))
    if tools_mode == "read_only" or not has_write:
        allowed = [n for n in registry.ORDER if n in registry.REGISTRY and registry.REGISTRY[n].kind != "write"]
    else:
        allowed = [n for n in registry.ORDER if n in registry.REGISTRY]

    # Create intent ("thêm một máy", "tạo máy mới"): the form/propose pair must be reachable
    # even when BM25 ranks other write tools first (Feedback #8), so make them mandatory.
    if _is_create_intent(text):
        mandatory.update(n for n in ("prepare_form", "propose_create_machine") if n in allowed)

    retriever = get_tool_retriever()
    expanded_text = expand_query(f"{text} {carried_intent}".strip())
    # 017: tool widget không tham gia BM25 (chỉ do intent ở trên ép), tránh đẩy tool khác khỏi top 5
    ui_skip = (set(ui.UI_TOOLS)
               - ({"switch_language"} if lang else set())
               - ({"browser_history"} if hist else set())
               - ({"table_action"} if table else set())
               - ({"menu_action"} if menu else set())
               - ({"point_element"} if point else set())
               - ({"notifications_panel"} if noti else set())
               - ({"menu_search"} if msearch else set())
               - ({"logout_site"} if logout else set())
               - ({"mark_notifications_read"} if mread else set()))
    candidates = [n for n in allowed if n not in ui_skip]
    retrieved = retriever.retrieve(expanded_text, limit=4, candidates=_prune_wrong_intent(text, candidates))

    # Budget throttling: if any large write schema is in candidates, cap at 4 tools
    large_write_tools = {"propose_update_machine", "propose_create_machine"}
    max_tools = 4 if any(w in retrieved for w in large_write_tools) else 5

    # Take mandatory tools first, then fill remaining slots with top retrieved tools
    chosen_set = set(mandatory)
    for tool_name in retrieved:
        if len(chosen_set) >= max_tools:
            break
        chosen_set.add(tool_name)

    # Preserve canonical order from registry.ORDER for llama-server KV cache stability (EGM F-10)
    ordered = [name for name in registry.ORDER if name in chosen_set]
    return ordered
