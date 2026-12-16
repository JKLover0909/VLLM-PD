"""Tool và bộ nhận diện hành động widget (017): đổi ngôn ngữ, back/reload."""
from __future__ import annotations

import re
import unicodedata

from .registry import tool

LANGS = {"vi": "vi", "en": "en", "ja": "ja", "zh-Hans": "zh-Hans"}
LANG_NAMES = {"vi": "Tiếng Việt", "en": "English", "ja": "Tiếng Nhật", "zh-Hans": "Tiếng Trung"}
UI_TOOLS = (
    "switch_language",
    "browser_history",
    "table_action",
    "menu_action",
    "point_element",
    "notifications_panel",
    "menu_search",
    "logout_site",
    "mark_notifications_read",
)
INTENT_ONLY_TOOLS = (
    "table_action",
    "menu_action",
    "point_element",
    "notifications_panel",
    "menu_search",
    "logout_site",
    "mark_notifications_read",
)
TABLE_OPS = ("page", "quick_search", "clear_filters", "export")
MENU_OPS = ("collapse", "expand")
NOTIFICATIONS_OPS = ("open", "close")
POINT_TARGETS = {
    "language": "nút đổi ngôn ngữ",
    "profile": "hồ sơ tài khoản",
    "notifications": "chuông thông báo",
    "menu_search": "ô tìm kiếm menu",
    "export": "nút xuất Excel",
}
MAX_TABLE_PAGE = 1000
MULTI_OP_NOTE = "Tôi chỉ thực hiện thao tác đầu tiên trong câu. Bạn gửi từng thao tác còn lại trong tin nhắn riêng nhé."
MENU_SEARCH_NOTE = "Ô tìm kiếm menu hiển thị tối đa 10 mục phù hợp và không tự chuyển trang."

_S = {"type": "string"}

LANGUAGE_SWITCH_RE = re.compile(r"^(?:(?:hãy|xin(?:\s+hãy)?|vui\s+lòng|làm\s+ơn|giúp\s+tôi)\s+)?(?:đổi|chuyển|switch|change)\s+(?:ngôn\s+ngữ|language)(?:\s+giao\s+diện)?$", re.I)
_LANG_STOP_RE = re.compile(r"(ngôn\s+ngữ\s+nào|hỗ\s+trợ|máy|mật\s+khẩu|làm\s+sao|cách|ở\s+đâu|\?)", re.I)
_POLITE_PREFIX = r"(?:(?:hãy|xin(?:\s+hãy)?|vui\s+lòng|làm\s+ơn|giúp\s+tôi)\s+)?"
_LANG_VERB = r"(?:đổi|chuyển|switch|change)"
_LANG_TARGET = r"(?:\s+(?:ngôn\s+ngữ|language|giao\s+diện|website|trang\s+web)){0,2}"
_LANG_SEP = r"\s+(?:sang|to|qua)\s+"
_LANG_TRAILING = r"(?:\s+(?:giúp\s+tôi|giùm\s+tôi|nhé|nha|đi|ngay))*"
_LANG_PATTERNS = (
    (re.compile(rf"^{_POLITE_PREFIX}{_LANG_VERB}{_LANG_TARGET}{_LANG_SEP}(?:tiếng\s+việt){_LANG_TRAILING}$", re.I), "vi"),
    (re.compile(rf"^{_POLITE_PREFIX}{_LANG_VERB}{_LANG_TARGET}{_LANG_SEP}(?:tiếng\s+anh|english){_LANG_TRAILING}$", re.I), "en"),
    (re.compile(rf"^{_POLITE_PREFIX}{_LANG_VERB}{_LANG_TARGET}{_LANG_SEP}(?:tiếng\s+nhật|japanese|日本語){_LANG_TRAILING}$", re.I), "ja"),
    (re.compile(rf"^{_POLITE_PREFIX}{_LANG_VERB}{_LANG_TARGET}{_LANG_SEP}(?:tiếng\s+(?:trung|hoa)|chinese|中文){_LANG_TRAILING}$", re.I), "zh-Hans"),
)
_BACK_RE = re.compile(r"^(?:quay\s+lại|trở\s+lại)(?:\s+trang(?:\s+trước)?)?$", re.I)
_RELOAD_RE = re.compile(r"^(?:tải|làm\s+mới)(?:\s+lại)?(?:\s+trang)?$", re.I)
_RELOAD_EN_RE = re.compile(r"^(?:reload|refresh)(?:\s+page)?$", re.I)
_TRAILING_RE = re.compile(r"[\s?.!,]+$")
_TRAILING_WORDS = ("nhé", "nha", "giúp tôi", "giùm tôi")


def _norm(text: str) -> str:
    """Chuẩn hoá, bỏ tiền tố màn hình và các dòng [Hệ thống ...] chèn thêm (lazy import vì guards import gói tools)."""
    from ..guards import strip_screen_prefix

    body = strip_screen_prefix(str(text or ""))
    body = " ".join(ln for ln in body.splitlines() if not ln.lstrip().startswith("["))
    return unicodedata.normalize("NFC", body).strip().lower()


# 018 Wave B: lệnh bảng/menu — danh sách đóng trên câu của chính người dùng
_UI_STOP_RE = re.compile(r"(làm\s+sao|cách|ở\s+đâu|thế\s+nào|được\s+không|là\s+gì|có\s+thể)", re.I)
_OPS_SPLIT_RE = re.compile(r"\s+(?:rồi|sau\s+đó|xong)\s+")
_POLITE_RE = re.compile(rf"^{_POLITE_PREFIX}")
_SCOPE = r"(?:trang|bảng)\s+(?:này|hiện\s+tại)"
_PAGE_RE = re.compile(r"^(?:(?:chuyển|đi|mở|xem)\s+)?(?:(?:sang|qua|đến|tới)\s+)?trang\s+(?:số\s+)?(\d{1,4})"
                      r"(?:\s+(?:của\s+)?(?:bảng|danh\s+sách)(?:\s+này)?)?$|^(?:go\s+to\s+)?page\s+(\d{1,4})$")
_SEARCH_RE = re.compile(rf"^(?:tìm\s+nhanh|tìm\s+kiếm|tìm|lọc)\s+(.+?)\s+(?:trong|ở|trên)\s+{_SCOPE}$")
_SEARCH_LEAD_RE = re.compile(r"^(?:máy|thiết\s+bị|dòng|từ\s+khoá|từ\s+khóa|chữ)\s+")
_CLEAR_RE = re.compile(r"^(?:xoá|xóa|bỏ|đặt\s+lại|reset)\s+(?:tất\s+cả\s+|hết\s+)?(?:các\s+)?bộ\s+lọc"
                       r"(?:\s+(?:của\s+|trên\s+)?(?:bảng|trang)(?:\s+này)?)?(?:\s+đi)?$|^(?:clear|reset)\s+(?:all\s+)?filters?$")
_EXPORT_RE = re.compile(rf"^(?:xuất|tải)\s+(?:file\s+|tệp\s+)?excel\s+(?:(?:của|cho)\s+)?{_SCOPE}$"
                        rf"|^(?:xuất|tải)\s+{_SCOPE}\s+(?:ra|sang|thành)\s+(?:file\s+|tệp\s+)?excel$")
_COLLAPSE_RE = re.compile(r"^(?:thu\s+gọn|thu\s+nhỏ|ẩn|đóng)\s+(?:thanh\s+)?menu(?:\s+bên\s+trái)?(?:\s+lại)?$")
_EXPAND_RE = re.compile(r"^(?:mở\s+rộng|mở|hiện)\s+(?:lại\s+)?(?:thanh\s+)?menu(?:\s+bên\s+trái)?(?:\s+ra)?(?:\s+lại)?$")


def _ui_segments(text: str) -> list[str]:
    """Các lệnh của câu (tách theo "rồi/sau đó/xong"); rỗng khi câu là câu hỏi/cách làm."""
    raw = str(text or "")
    t = _norm(raw)
    if "?" in raw or _UI_STOP_RE.search(t):
        return []
    parts = []
    for seg in _OPS_SPLIT_RE.split(t):
        seg = _TRAILING_RE.sub("", seg).strip()
        for word in _TRAILING_WORDS:
            if seg.endswith(" " + word):
                seg = seg[: -len(word) - 1].strip()
        seg = _POLITE_RE.sub("", seg).strip()
        if seg:
            parts.append(seg)
    return parts


def search_text(value) -> str:
    """Chuỗi tìm nhanh chuẩn hoá: NFC, bỏ ngoặc kép, chữ thường, bỏ danh từ dẫn ("máy", "thiết bị")."""
    s = unicodedata.normalize("NFC", str(value or "")).strip().strip("\"'“”‘’").strip().lower()
    return _SEARCH_LEAD_RE.sub("", s).strip()


def _table_from(seg: str) -> dict | None:
    m = _PAGE_RE.match(seg)
    if m:
        n = int(m.group(1) or m.group(2))
        return {"type": "table", "op": "page", "page": n} if 1 <= n <= MAX_TABLE_PAGE else None
    m = _SEARCH_RE.match(seg)
    if m:
        s = search_text(m.group(1))
        return {"type": "table", "op": "quick_search", "text": s} if 1 <= len(s) <= 100 else None
    if _CLEAR_RE.match(seg):
        return {"type": "table", "op": "clear_filters"}
    if _EXPORT_RE.match(seg):
        return {"type": "table", "op": "export"}
    return None


def table_intent(text: str) -> dict | None:
    """`ui_action` bảng của lệnh ĐẦU TIÊN trong câu, None khi không phải lệnh bảng."""
    parts = _ui_segments(text)
    return _table_from(parts[0]) if parts else None


def menu_intent(text: str) -> str | None:
    """`collapse`/`expand` khi lệnh đầu tiên là thu gọn/mở rộng thanh menu."""
    parts = _ui_segments(text)
    if parts and _COLLAPSE_RE.match(parts[0]):
        return "collapse"
    if parts and _EXPAND_RE.match(parts[0]):
        return "expand"
    return None


# 019 Wave C: chỉ phần tử, thông báo, tìm trong menu
_POINT_STOP_RE = re.compile(r"(làm\s+sao|cách|thế\s+nào|được\s+không|là\s+gì|tại\s+sao|vì\s+sao|khi\s+nào|bao\s+nhiêu)", re.I)
_POINT_LEAD_RE = re.compile(r"^(?:chỉ\s+(?:cho\s+)?tôi|chỉ\s+giúp(?:\s+tôi)?|tô\s+sáng|highlight)\s+(.+?)(?:\s+ở\s+đâu)?$", re.I)
_POINT_TRAIL_RE = re.compile(r"^(.+?)\s+ở\s+đâu$", re.I)
_POINT_TARGETS_RE = (
    ("language", re.compile(r"^(?:(?:nút|biểu\s+tượng|icon)\s+)?(?:(?:đổi\s+)?ngôn\s+ngữ(?:\s+giao\s+diện)?|quả\s+địa\s+cầu)$", re.I)),
    ("profile", re.compile(r"^(?:(?:nút|biểu\s+tượng|icon|mục)\s+)?(?:hồ\s+sơ(?:\s+cá\s+nhân)?|avatar|ảnh\s+đại\s+diện|tài\s+khoản)$", re.I)),
    ("notifications", re.compile(r"^(?:(?:nút|biểu\s+tượng|icon|panel|bảng)\s+)?(?:chuông(?:\s+thông\s+báo)?|thông\s+báo)$", re.I)),
    ("menu_search", re.compile(r"^(?:(?:nút|biểu\s+tượng|icon|ô|thanh)\s+)?(?:tìm(?:\s+kiếm)?(?:\s+trong)?\s+menu|ô\s+tìm(?:\s+kiếm)?)$", re.I)),
    ("export", re.compile(r"^(?:(?:nút|biểu\s+tượng|icon)\s+)?xuất(?:\s+(?:file\s+|tệp\s+)?excel)$|^nút\s+xuất$", re.I)),
)
_POINT_TRAIL_WORDS = ("vậy", "thế", "nhỉ", "nhé", "nha", "giúp tôi", "giùm tôi", "trên màn hình", "trên trang")
_NOTI_RE = re.compile(r"^(mở|đóng)\s+(?:(?:panel|bảng)\s+)?(?:thông\s+báo|chuông(?:\s+thông\s+báo)?)(?:\s+(?:ra|lên|lại))?$", re.I)
_MENU_SEARCH_1_RE = re.compile(r"^tìm(?:\s+kiếm)?\s+(?:trong\s+)?menu\s+(.+)$", re.I)
_MENU_SEARCH_2_RE = re.compile(r"^tìm(?:\s+kiếm)?\s+(.+?)\s+trong\s+menu$", re.I)


def point_intent(text: str) -> str | None:
    """Tên mục cần chỉ (`language|profile|notifications|menu_search|export`) khi người dùng hỏi ở đâu hoặc nhờ chỉ."""
    t = _TRAILING_RE.sub("", _norm(text)).strip()
    if not t or _POINT_STOP_RE.search(t):
        return None
    t = _POLITE_RE.sub("", t).strip()
    for word in _POINT_TRAIL_WORDS:
        if t.endswith(" " + word):
            t = t[: -len(word) - 1].strip()
    m = _POINT_LEAD_RE.match(t) or _POINT_TRAIL_RE.match(t)
    if not m:
        return None
    phrase = m.group(1).strip()
    for target, rx in _POINT_TARGETS_RE:
        if rx.match(phrase):
            return target
    return None


def notifications_intent(text: str) -> str | None:
    """`open`/`close` khi câu yêu cầu mở hoặc đóng bảng thông báo."""
    parts = _ui_segments(text)
    if not parts:
        return None
    m = _NOTI_RE.match(parts[0])
    if not m:
        return None
    return "open" if m.group(1) == "mở" else "close"


def menu_search_text(value) -> str:
    """Chuỗi tìm kiếm menu: NFC, bỏ ngoặc kép, chữ thường."""
    return unicodedata.normalize("NFC", str(value or "")).strip().strip("\"'“”‘’").strip().lower()


def menu_search_intent(text: str) -> str | None:
    """Chuỗi cần tìm trong menu (1..100 ký tự) khi có từ 'menu', None khi không."""
    parts = _ui_segments(text)
    if not parts:
        return None
    m = _MENU_SEARCH_1_RE.match(parts[0]) or _MENU_SEARCH_2_RE.match(parts[0])
    if not m:
        return None
    s = menu_search_text(m.group(1))
    return s if 1 <= len(s) <= 100 else None


# 020 Wave D: đăng xuất & đánh dấu đã đọc tất cả thông báo (luôn đòi thẻ xác nhận trên widget)
_WAVE_D_STOP_RE = re.compile(r"(làm\s+sao|cách|ở\s+đâu|thế\s+nào|được\s+không|là\s+gì|\?)", re.I)
_WAVE_D_PREFIX = r"(?:(?:cho\s+tôi|hãy|xin(?:\s+hãy)?|vui\s+lòng|làm\s+ơn|giúp\s+tôi)\s+)?"
_LOGOUT_RE_1 = re.compile(
    rf"^{_WAVE_D_PREFIX}(?:đăng\s+xuất|thoát|logout|log\s+out|sign\s+out)"
    r"(?:\s+khỏi)?"
    r"(?:\s+(?:website|hệ\s+thống|tài\s+khoản|trang\s+web|msm))?$",
    re.I,
)
_LOGOUT_RE_2 = re.compile(
    r"^(?:cho\s+tôi\s+|hãy\s+|giúp\s+tôi\s+)?"
    r"(?:đăng\s+xuất|thoát)"
    r"(?:\s+(?:giúp|giùm))?(?:\s+tôi)?$",
    re.I,
)
_MARK_READ_RE_1 = re.compile(
    rf"^{_WAVE_D_PREFIX}(?:đánh\s+dấu|đặt)"
    r"(?:\s+(?:tất\s+cả|hết|toàn\s+bộ))?"
    r"(?:\s+thông\s+báo)?"
    r"(?:\s+(?:là|thành))?"
    r"\s+đã\s+đọc"
    r"(?:\s+(?:hết|tất\s+cả))?$",
    re.I,
)
_MARK_READ_RE_2 = re.compile(rf"^{_WAVE_D_PREFIX}đọc\s+hết\s+thông\s+báo$", re.I)
_MARK_READ_RE_3 = re.compile(r"^mark\s+all(?:\s+notifications)?(?:\s+as)?\s+read$", re.I)


def _strip_wave_d_trailing(t: str) -> str:
    t = _TRAILING_RE.sub("", t).strip()
    for word in ("nhé", "nha", "đi", "ngay"):
        suffix = " " + word
        if t.endswith(suffix):
            t = t[: -len(suffix)].strip()
    return t


def logout_intent(text: str) -> str | None:
    """`'logout'` khi câu là lệnh đăng xuất (loại trừ câu hỏi/có tên máy), None khi không."""
    raw = str(text or "")
    t = _norm(raw)
    if "?" in raw or not t or _WAVE_D_STOP_RE.search(t):
        return None
    t = _strip_wave_d_trailing(t)
    if _LOGOUT_RE_1.match(t) or _LOGOUT_RE_2.match(t):
        return "logout"
    for word in ("giúp tôi", "giùm tôi"):
        suffix = " " + word
        if t.endswith(suffix):
            t = t[: -len(suffix)].strip()
    if _LOGOUT_RE_1.match(t):
        return "logout"
    return None


def mark_read_intent(text: str) -> str | None:
    """`'mark_all_read'` khi câu là lệnh đánh dấu đã đọc tất cả thông báo, None khi không."""
    raw = str(text or "")
    t = _norm(raw)
    if "?" in raw or not t or _WAVE_D_STOP_RE.search(t):
        return None
    t = _strip_wave_d_trailing(t)
    for word in ("giúp tôi", "giùm tôi"):
        suffix = " " + word
        if t.endswith(suffix):
            t = t[: -len(suffix)].strip()
    if _MARK_READ_RE_1.match(t) or _MARK_READ_RE_2.match(t) or _MARK_READ_RE_3.match(t):
        return "mark_all_read"
    return None


ACTION_NOTES = {
    "quick_search": "Tìm nhanh chỉ lọc các dòng đang hiển thị ở trang hiện tại của bảng, không tìm toàn bộ danh sách.",
    "clear_filters": "Thao tác này xóa bộ lọc của bảng; bộ lọc nhanh (chip) phía trên bảng giữ nguyên.",
    "export": "File Excel chỉ gồm các dòng đang hiển thị ở trang hiện tại. Nếu trình duyệt chặn tải xuống, "
              "bạn bấm nút Xuất Excel trên thanh công cụ của bảng.",
    "logout": "Thao tác chỉ chạy sau khi bạn bấm Xác nhận trên thẻ xác nhận.",
    "mark_all_read": "Thao tác chỉ chạy sau khi bạn bấm Xác nhận trên thẻ xác nhận.",
}


def action_notes(action: dict | None, user_text: str) -> list[str]:
    """Câu bắt buộc nối vào câu trả lời của lượt có `ui_action` (phạm vi thao tác, chỉ lệnh đầu chạy)."""
    if not action or action.get("type") == "highlight":
        return []
    notes = [ACTION_NOTES[action["op"]]] if action.get("type") == "table" and action.get("op") in ACTION_NOTES else []
    if action.get("type") == "menu_search":
        notes.append(MENU_SEARCH_NOTE)
    if action.get("type") in ("logout", "mark_all_read"):
        notes.append(ACTION_NOTES[action["type"]])
    if has_more_ops(user_text):
        notes.append(MULTI_OP_NOTE)
    return notes


def ui_intent(text: str) -> bool:
    """True khi câu là lệnh widget: không phải lượt thao tác ghi."""
    return bool(
        language_intent(text)
        or history_intent(text)
        or table_intent(text)
        or menu_intent(text)
        or point_intent(text)
        or notifications_intent(text)
        or menu_search_intent(text)
        or logout_intent(text)
        or mark_read_intent(text)
    )


def has_more_ops(text: str) -> bool:
    """True khi câu có hơn một lệnh (chỉ lệnh đầu được thực hiện)."""
    return len(_ui_segments(text)) > 1


def language_intent(text: str) -> str | None:
    """Mã ngôn ngữ khi câu là lệnh đổi ngôn ngữ, None khi là câu hỏi/câu khác."""
    t = _norm(text)
    if "?" in str(text or "") or _LANG_STOP_RE.search(t):
        return None
    t = _TRAILING_RE.sub("", t)
    for rx, code in _LANG_PATTERNS:
        if rx.match(t):
            return code
    return None


def history_intent(text: str) -> str | None:
    """`back`/`reload` cho đúng cụm ngắn, None cho câu dài hay câu hỏi."""
    t = _TRAILING_RE.sub("", _norm(text))
    for word in _TRAILING_WORDS:
        suffix = " " + word
        if t.endswith(suffix):
            t = t[: -len(suffix)].strip()
    if _BACK_RE.match(t):
        return "back"
    if _RELOAD_RE.match(t) or _RELOAD_EN_RE.match(t):
        return "reload"
    return None


def filter_ui_action(calls: list[dict], user_text: str) -> bool:
    """True = giữ `ui_action` của lượt: câu khớp intent và model không gọi tool nội dung nào khác."""
    action = next((c.get("ui_action") for c in calls if c.get("ui_action")), None)
    if not action:
        return False
    kind = action.get("type")
    if kind == "language":
        keep = language_intent(user_text) == action.get("lang")
    elif kind == "history":
        keep = history_intent(user_text) == action.get("op")
    elif kind == "table":
        keep = table_intent(user_text) == action
    elif kind == "menu":
        keep = menu_intent(user_text) == action.get("op")
    elif kind == "point":
        keep = point_intent(user_text) == action.get("target")
    elif kind == "notifications":
        keep = notifications_intent(user_text) == action.get("op")
    elif kind == "menu_search":
        keep = menu_search_intent(user_text) == action.get("text")
    elif kind == "logout":
        keep = logout_intent(user_text) == kind
    elif kind == "mark_all_read":
        keep = mark_read_intent(user_text) == kind
    else:
        keep = False
    if not keep:
        return False
    for c in calls:
        name = c.get("tool")
        if name in UI_TOOLS or name == "navigate_page" or c.get("ui_action"):
            continue
        if name == "search_docs" and (c.get("origin") == "docs" or kind == "point"):
            continue   # chỉ vị trí là câu hỏi "ở đâu": model tra KB rồi chỉ là bình thường (tô sáng không ghi gì)
        return False
    return True


@tool("switch_language", "Đổi ngôn ngữ hiển thị của website MSM sang ngôn ngữ người dùng yêu cầu ('tiếng Anh', "
      "'tiếng Nhật', 'tiếng Trung', 'tiếng Việt'). Chỉ dùng khi người dùng nói rõ muốn đổi ngôn ngữ giao diện.",
      {"lang": _S}, ["lang"])
def switch_language(tb, lang):
    code = str(lang or "").strip()
    if code not in LANGS:
        code = language_intent(f"đổi sang {code}") or code   # mô hình có thể gửi "tiếng Nhật" thay vì "ja"
    if code not in LANGS:
        return {"error": "BAD_ARGS",
                "message": "Ngôn ngữ không hỗ trợ (chỉ có vi, en, ja, zh-Hans)."}
    return {"ui_action": {"type": "language", "lang": code},
            "message": f"Đang đổi ngôn ngữ sang {LANG_NAMES[code]}…"}


@tool("browser_history", "Quay lại trang trước hoặc tải lại trang web MSM theo yêu cầu người dùng "
      "('quay lại', 'trở lại', 'tải lại trang', 'làm mới trang', 'reload', 'refresh').",
      {"op": _S}, ["op"])
def browser_history(tb, op):
    op = str(op or "").strip().lower()
    if op == "back":
        message = "Đang quay lại trang trước…"
    elif op == "reload":
        message = "Đang tải lại trang…"
    else:
        return {"error": "BAD_ARGS", "message": "Hành động không hợp lệ (chỉ hỗ trợ back, reload)."}
    return {"ui_action": {"type": "history", "op": op}, "message": message}


_TABLE_MSG = {
    "clear_filters": ("Đang xóa bộ lọc của bảng (lọc cột, sắp xếp, phân trang, tìm nhanh). "
                      "Bộ lọc nhanh (chip) phía trên bảng giữ nguyên…"),
    "export": ("Đang xuất Excel các dòng đang hiển thị ở trang hiện tại của bảng. Nếu trình duyệt chặn tải xuống, "
               "bạn bấm nút Xuất Excel trên thanh công cụ của bảng…"),
}


@tool("table_action", "Thao tác bảng dữ liệu trên màn hình web MSM đang mở: sang trang số N (op='page', page=N), "
      "tìm nhanh trong trang hiện tại của bảng (op='quick_search', text=chuỗi cần tìm), xóa bộ lọc của bảng "
      "(op='clear_filters'), xuất Excel trang hiện tại (op='export'). Chỉ dùng khi người dùng ra lệnh thao tác "
      "trên bảng đang xem; tra cứu dữ liệu máy thì dùng search_machines.",
      {"op": _S, "page": {"type": "integer"}, "text": _S}, ["op"])
def table_action(tb, op, page=None, text=None):
    op = str(op or "").strip().lower()
    if op == "page":
        try:
            n = int(page)
        except (TypeError, ValueError):
            n = 0
        if not 1 <= n <= MAX_TABLE_PAGE:
            return {"error": "BAD_ARGS", "message": "Số trang không hợp lệ."}
        return {"ui_action": {"type": "table", "op": "page", "page": n},
                "message": f"Đang chuyển bảng sang trang {n}…"}
    if op == "quick_search":
        s = search_text(text)
        if not 1 <= len(s) <= 100:
            return {"error": "BAD_ARGS", "message": "Chuỗi tìm nhanh phải dài 1-100 ký tự."}
        return {"ui_action": {"type": "table", "op": "quick_search", "text": s},
                "message": (f"Đang tìm nhanh \"{s}\" trong trang hiện tại của bảng "
                            "(chỉ lọc các dòng đang hiển thị, không tìm toàn bộ danh sách)…")}
    if op in _TABLE_MSG:
        return {"ui_action": {"type": "table", "op": op}, "message": _TABLE_MSG[op]}
    return {"error": "BAD_ARGS", "message": "Thao tác bảng không hợp lệ (page, quick_search, clear_filters, export)."}


@tool("menu_action", "Thu gọn (op='collapse') hoặc mở rộng (op='expand') thanh menu bên trái của website MSM "
      "theo yêu cầu người dùng.", {"op": _S}, ["op"])
def menu_action(tb, op):
    op = str(op or "").strip().lower()
    if op not in MENU_OPS:
        return {"error": "BAD_ARGS", "message": "Thao tác menu không hợp lệ (collapse, expand)."}
    return {"ui_action": {"type": "menu", "op": op},
            "message": "Đang thu gọn thanh menu…" if op == "collapse" else "Đang mở rộng thanh menu…"}


@tool("point_element", "Chỉ vị trí hoặc tô sáng một phần tử giao diện trên màn hình web MSM "
      "(target: 'language', 'profile', 'notifications', 'menu_search', 'export'). "
      "Chỉ dùng khi người dùng hỏi ở đâu hoặc nhờ chỉ/tô sáng phần tử đó.",
      {"target": _S}, ["target"])
def point_element(tb, target):
    t = str(target or "").strip().lower()
    if t not in POINT_TARGETS:
        return {"error": "BAD_ARGS",
                "message": "Phần tử không hợp lệ (language, profile, notifications, menu_search, export)."}
    return {"ui_action": {"type": "point", "target": t},
            "message": f"Đang chỉ vị trí {POINT_TARGETS[t]} trên màn hình…"}


@tool("notifications_panel", "Mở (op='open') hoặc đóng (op='close') bảng thông báo (chuông thông báo) trên website MSM "
      "theo yêu cầu người dùng.", {"op": _S}, ["op"])
def notifications_panel(tb, op):
    op = str(op or "").strip().lower()
    if op not in NOTIFICATIONS_OPS:
        return {"error": "BAD_ARGS", "message": "Thao tác thông báo không hợp lệ (open, close)."}
    return {"ui_action": {"type": "notifications", "op": op},
            "message": "Đang mở bảng thông báo…" if op == "open" else "Đang đóng bảng thông báo…"}


@tool("menu_search", "Nhập từ khóa vào ô tìm kiếm menu trên thanh tiêu đề website MSM (lọc tối đa 10 mục menu, "
      "không tự chuyển trang). Chỉ dùng khi người dùng yêu cầu tìm trong menu.",
      {"text": _S}, ["text"])
def menu_search(tb, text):
    s = menu_search_text(text)
    if not 1 <= len(s) <= 100:
        return {"error": "BAD_ARGS", "message": "Từ khóa tìm kiếm menu phải dài 1-100 ký tự."}
    return {"ui_action": {"type": "menu_search", "text": s},
            "message": f'Đang tìm "{s}" trong ô tìm kiếm menu (hiển thị tối đa 10 mục phù hợp, không tự chuyển trang)…'}


@tool("logout_site", "Đăng xuất tài khoản người dùng hiện tại khỏi website MSM. "
      "Chỉ dùng khi người dùng yêu cầu đăng xuất hoặc thoát tài khoản.",
      {}, [])
def logout_site(tb):
    return {"ui_action": {"type": "logout"},
            "message": "Đang chuẩn bị đăng xuất khỏi website MSM. Thao tác chỉ chạy sau khi bạn bấm Xác nhận trên thẻ xác nhận…"}


@tool("mark_notifications_read", "Đánh dấu tất cả thông báo là đã đọc trên website MSM. "
      "Chỉ dùng khi người dùng yêu cầu đánh dấu đã đọc toàn bộ thông báo.",
      {}, [])
def mark_notifications_read(tb):
    return {"ui_action": {"type": "mark_all_read"},
            "message": "Đang chuẩn bị đánh dấu tất cả thông báo là đã đọc. Thao tác chỉ chạy sau khi bạn bấm Xác nhận trên thẻ xác nhận…"}


