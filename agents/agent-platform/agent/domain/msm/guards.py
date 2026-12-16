"""Guard/guardrail dùng chung giữa engine cũ (Agent) và graph — một bản code, một chuỗi request LLM."""
from __future__ import annotations

import json
import re
import unicodedata

from .rules import _fold
from .tools import WRITE_TOOLS, ui
from .trace import log


ACTION_WORDS = ("hiệu chuẩn", "phán định", "thêm", "tạo", "chuyển", "lưu trữ", "khôi phục",
                "kế hoạch", "msa", "bao nhiêu", "danh sách", "quá hạn", "hết hạn", "đến hạn",
                "hạn hiệu chuẩn", "tình trạng", "tổng quan", "phụ trách",
                "tìm người", "tra người", "tìm nhân viên", "tra nhân viên", "tra cứu nhân viên", "tra cứu")
INFO_REQUEST = ("thông tin máy", "thông tin của máy", "chi tiết máy", "chi tiết của máy",
                "xem máy", "cho tôi xem máy", "tình trạng máy")
CLAIM_PHRASES = ("đã soạn", 'gõ "xác nhận', 'gõ **"xác nhận', "chờ người dùng xác nhận", "thành công",
                 "chuỗi api")
ASK_MARKERS = ("cần bạn cung cấp", "vui lòng cung cấp", "bạn cung cấp", "thông tin sau",
               "(bắt buộc)", "cho tôi biết", "bạn vui lòng cho")
HOWTO_MARKERS = ("nhập gì", "là gì", "ràng buộc gì", "thế nào", "ra sao", "như nào", "quy trình",
                 "quy tắc", "cần làm gì", "phải làm gì")
CORRECTION_MARKERS = ("nhầm", "ý tôi là", "ý là", "mã là", "mã máy là")
DOC_QUESTION_MARKERS = ("ở đâu", "chỗ nào", "màn hình nào", "menu nào", "tại sao", "vì sao", "làm sao", "cách",
                        "hướng dẫn", "quy trình", "quy tắc", "nhập gì", "ràng buộc gì", "cần làm gì",
                        "phải làm gì")
NO_ASK_CLAIMS = ("đã soạn", "chờ người dùng xác nhận", 'gõ "xác nhận', 'gõ **"xác nhận')
FOLLOWUP_WORDS = ("tháng trước", "tháng sau", "tháng này", "năm trước", "năm sau", "năm nay",
                  "tuần trước", "tuần sau", "hôm qua", "ngày mai", "lần trước", "vậy còn", "thì sao")
LAZY_TIME_REFUSAL = re.compile(
    r"(?:định dạng|format|yyyy-mm|tháng nào|năm nào|tháng mấy|năm mấy|tháng cần|năm cần|cung cấp tháng|cung cấp năm)",
    re.I,
)
ARBITRARY_WORDS = ("bất kỳ", "bất kì", "ngẫu nhiên", "nào cũng được", "gì cũng được", "sao cũng được",
                   "đại một máy", "đại 1 máy", "tuỳ ý", "tùy ý")
DATA_CLAIM = re.compile(
    r"(?:gồm|có(?:\s+tất\s+cả)?|tổng(?:\s+cộng)?|tổng\s+số(?:\s+(?:máy|thiết bị))?)"
    r"\s*:?\s*(?:là\s+)?\*{0,2}\s*\d+\s*\*{0,2}\s*(?:máy|thiết bị)"
    r"|tổng\s+số\s+(?:máy|thiết bị)\s*(?:là|:)\s*\*{0,2}\s*\d+"
    r"|\*{0,2}\b\d+\s*\*{0,2}\s*(?:máy|thiết bị)\*{0,2}\s+(?:đang|bị|đã|sắp|quá)"
    r"|không\s+có\s+(?:máy|thiết bị)", re.I)
NEGATIVE_PERSON_CLAIM = re.compile(
    r"không\s+(?:tìm\s+thấy|có)\s+(?:thông\s+tin\s+)?(?:về\s+)?nhân\s+viên", re.I)
CREATE_WORDS = ("thêm máy", "tạo máy", "thêm thiết bị", "tạo thiết bị")
CREATE_PATTERN = re.compile(r"(?:thêm|tạo)\s+(?:[\w\s]{0,15}\s+)?(?:máy|thiết bị)", re.I)


CERT_WRITE = re.compile(r"(nhập|cập nhật|ghi|điền|update|enter|record).{0,60}(theo|từ|bằng|according to|from)"
                        r".{0,20}(chứng chỉ|chứng nhận|giấy|certificate|cert)", re.I | re.S)

NUDGE = ("[HỆ THỐNG] Bạn CHƯA gọi tool nào. Dữ liệu và thao tác "
         "chỉ có được qua tool: gọi ngay prepare_form (nếu thiếu trường bắt buộc để người dùng điền form), "
         "propose_* (cho thao tác ghi đã đủ thông tin), hoặc get_/search_ (cho tra cứu).")

NUDGE_CREATE = ("[HỆ THỐNG] Người dùng yêu cầu thêm/tạo máy nhưng chưa đủ thông tin: "
                "bắt buộc gọi ngay tool prepare_form(kind='create_machine') để mở form điền thông tin. "
                "Tuyệt đối KHÔNG liệt kê danh sách trường ra văn bản bắt người dùng gõ tay.")

NUDGE_DATA = ("[HỆ THỐNG] Đã có kết quả search_docs nhưng câu hỏi cần dữ liệu hoặc thao tác: gọi get_/search_ "
              "để tra cứu, prepare_form hoặc propose_* để thao tác.")

NUDGE_MULTI = ("[HỆ THỐNG] Đã xác định {n} máy: {ids}. Gọi ngay tool propose_* cho TỪNG máy (hoặc prepare_form "
               "nếu thiếu trường), không hỏi lại mã máy.")

NUDGE_ARBITRARY = ("[HỆ THỐNG] Người dùng yêu cầu xem/tra cứu máy bất kỳ hoặc nói 'máy nào cũng được': "
                   "bắt buộc gọi ngay search_machines để lấy danh sách máy (hoặc get_machine_detail), "
                   "tuyệt đối KHÔNG hỏi lại đòi mã máy.")


def has_doc_question(text: str) -> bool:
    t = _fold(text)
    return any(re.search(rf"\b{re.escape(_fold(m))}\b", t) for m in DOC_QUESTION_MARKERS)


def _is_question(t: str) -> bool:
    return any(q in t for q in HOWTO_MARKERS) or has_doc_question(t)


_SCREEN_MACHINE_RE = re.compile(r"^\[Màn hình hiện tại:[^\]]*— máy đang mở:\s*([^\]]+)\]$")
COREFERENCE_DEICTIC_RE = re.compile(
    r"(?<!\w)(?:(?:máy|thiết bị|con|cái)\s+(?:đó|đấy|ấy|này|kia|trên)(?!\w)"
    r"|cả\s+(?:\d|hai|ba|bốn|năm|mấy)\s+(?:máy|thiết bị)(?!\w)|nó(?!\w))",
    re.IGNORECASE,
)


def strip_screen_prefix(text: str) -> str:
    head, sep, rest = text.partition("\n")
    if head.startswith("[Màn hình hiện tại:") and head.endswith("]"):
        return rest if sep else ""
    return text


def sanitize_screen_param(v: str | None) -> str | None:
    """Reject screen params (page/machine_id) carrying brackets, control chars or suspicious length."""
    if not v or not isinstance(v, str) or len(v) > 120:
        return None
    if any(c in "[]\r\n  " or ord(c) < 32 or ord(c) == 127 or unicodedata.category(c).startswith("C")
           for c in v):
        return None
    return v


def extract_screen_machine(text: str) -> str | None:
    head, _, _ = (text or "").partition("\n")
    m = _SCREEN_MACHINE_RE.match(head)
    return (m.group(1).strip() or None) if m else None


def has_coreference_marker(text: str) -> bool:
    body = unicodedata.normalize("NFC", strip_screen_prefix(text or ""))
    return bool(COREFERENCE_DEICTIC_RE.search(body))


def nudge_message(user_text: str, has_docs: bool = False, targets=()) -> str:
    if targets:
        return NUDGE_MULTI.format(n=len(targets), ids=", ".join(targets))
    t = user_text.lower()
    if any(w in t for w in ARBITRARY_WORDS):
        return NUDGE_ARBITRARY
    if is_create_intent(t) and not _is_question(t):
        return NUDGE_CREATE
    if has_docs:
        return NUDGE_DATA
    return NUDGE


def should_fallback_create_form(user_text: str) -> bool:
    t = user_text.lower()
    return is_create_intent(t) and not _is_question(t)


UPDATE_WORDS = ("sửa máy", "sửa thông tin", "đổi tên", "cập nhật thông tin", "chỉnh sửa máy", "chỉnh sửa thông tin")
CALIB_WORDS = ("bắt đầu hiệu chuẩn", "nhập hiệu chuẩn", "tiến hành hiệu chuẩn", "làm hiệu chuẩn", "ghi nhận hiệu chuẩn", "ghi hiệu chuẩn")
JUDGE_WORDS = ("phán định máy", "phán định kết quả", "nhập phán định", "chốt phán định")
READ_MARKERS = ("hạn", "kế hoạch", "báo cáo", "lịch sử", "lần", "gần nhất", "kết quả", "thời hạn", "danh sách", "ai", "bao nhiêu", "khi nào", "ngày nào", "chưa", "gì", "sao", "thế nào")


def _is_fallback_question(t: str) -> bool:
    return _is_question(t) or any(m in t for m in ("khi nào", "lần cuối", "chưa", "bao nhiêu", "ngày nào", "ở đâu", "ai", "thế nào", "như thế nào", "?"))


def should_fallback_update_form(user_text: str, linked: list[str]) -> bool:
    """True khi câu là yêu cầu sửa thông tin đúng MỘT máy (EGM M9)."""
    if len(linked) != 1:
        return False
    t = user_text.lower()
    if _is_fallback_question(t) or any(cw in t for cw in ("hiệu chuẩn", "phán định")):
        return False
    # Nếu có từ chỉ việc đọc (lần cập nhật, cập nhật gần nhất...) mà không có mệnh lệnh sửa máy rõ ràng -> False
    if any(rm in t for rm in ("lần", "gần nhất", "lịch sử")):
        return False
    return any(w in t for w in UPDATE_WORDS) or ("sửa" in t and "máy" in t) or ("cập nhật" in t and "máy" in t)


def should_fallback_calib_form(user_text: str, linked: list[str]) -> bool:
    """True khi câu là yêu cầu nhập hiệu chuẩn đúng MỘT máy (EGM M9)."""
    if len(linked) != 1:
        return False
    t = user_text.lower()
    if _is_fallback_question(t):
        return False
    # Phải có động từ/cụm thao tác hiệu chuẩn, không phải hỏi hạn/kế hoạch/báo cáo
    if any(rm in t for rm in ("hạn", "kế hoạch", "báo cáo", "thời hạn", "lịch sử", "kỳ")):
        return False
    return any(w in t for w in CALIB_WORDS)


def should_fallback_judge_form(user_text: str, linked: list[str]) -> bool:
    """True khi câu là yêu cầu phán định đúng MỘT máy mà chưa nêu kết quả (EGM R7)."""
    if len(linked) != 1:
        return False
    t = user_text.lower()
    if _is_fallback_question(t):
        return False
    # Nếu câu đã có kết quả phán định (Đạt / Không đạt / OK / NG) -> thao tác ghi trực tiếp, không mở form
    if any(res in t for res in ("đạt", "không đạt", "pass", "fail", "ok", "ng")):
        return False
    return any(w in t for w in JUDGE_WORDS) or ("phán định" in t and not any(rm in t for rm in ("khi nào", "thế nào", "là gì", "như thế nào")))


INFO_WRITE_WORDS = (
    "sửa", "thay đổi", "cập nhật", "chỉnh sửa", "đổi tên",
    "thêm", "tạo", "xóa", "chuyển", "lưu trữ", "khôi phục",
    "hiệu chuẩn", "phán định", "đăng xuất",
)


def info_request_tcs(user_text: str, linked: list[str]) -> list[dict]:
    """Harness fallback for single-machine plain info requests (H31 18/11)."""
    if len(linked) != 1:
        return []
    clean = strip_screen_prefix(user_text).strip()
    if ui.ui_intent(clean):
        return []
    t = clean.lower()
    if not any(w in t for w in INFO_REQUEST):
        return []
    if is_create_intent(t):
        return []
    if any(w in t for w in UPDATE_WORDS) or any(w in t for w in CALIB_WORDS) or any(w in t for w in JUDGE_WORDS):
        return []
    if any(w in t for w in INFO_WRITE_WORDS):
        return []
    return [{
        "id": "call_get_machine_detail_fallback",
        "type": "function",
        "function": {
            "name": "get_machine_detail",
            "arguments": json.dumps({"machine_id": linked[0]}, ensure_ascii=False),
        },
    }]


DIGEST_RE = re.compile(r"\bban tin\b|\bdigest\b", re.I)


def digest_intent(text: str) -> bool:
    """True khi câu là yêu cầu bản tin (D1 18/11: "Bản tin hôm nay của tôi có gì?")."""
    return bool(DIGEST_RE.search(_fold(strip_screen_prefix(text))))


def digest_tcs(text: str) -> list[dict]:
    """Harness fallback cho câu xin bản tin mà model không gọi tool (D1 18/11)."""
    if not digest_intent(text):
        return []
    return [{
        "id": "call_get_daily_digest_fallback",
        "type": "function",
        "function": {"name": "get_daily_digest", "arguments": "{}"},
    }]


FAKE_FALLBACK = ("Tôi CHƯA soạn được thao tác nào cho yêu cầu này (không có thao tác chờ xác nhận). "
                 "Bạn vui lòng nói rõ mã máy và nội dung cần làm.")
FAKE_FALLBACK_GENERIC = ("Tôi chưa xử lý được yêu cầu này. Bạn nói rõ hơn giúp tôi bạn muốn tra cứu thiết bị, "
                         "xem hướng dẫn hay thực hiện thao tác nào nhé.")
FALLBACK_HISTORY = "[Lượt trước chưa xử lý được]"


def needs_tool(user_text: str, answer: str) -> bool:
    """Câu trả lời có khẳng định đã soạn/đã làm gì đó — chỉ đúng với câu khẳng định, không phải chữ "xác nhận" đơn lẻ.

    19/11: câu giới thiệu năng lực ("bạn bấm Xác nhận mới thực hiện") chứa "xác nhận" nên bị coi là bịa thao tác.
    """
    t, a = user_text.lower(), answer.lower()
    return any(w in t for w in ACTION_WORDS) or any(c in a for c in CLAIM_PHRASES)


def asks_for_info(answer: str) -> bool:
    """Câu trả lời đang hỏi lại trường bắt buộc (không phải bịa thao tác)."""
    a = answer.lower()
    return any(m in a for m in ASK_MARKERS) and not any(c in a for c in NO_ASK_CLAIMS)


def incomplete_or_data_claim(answer: str) -> bool:
    s = answer.strip()
    return s.endswith(":") or bool(DATA_CLAIM.search(s))


def is_create_intent(text: str) -> bool:
    t = text.lower()
    return any(w in t for w in CREATE_WORDS) or bool(CREATE_PATTERN.search(t))


def is_clarifying(answer: str, linked: list[str]) -> bool:
    """Câu trả lời là một câu hỏi làm rõ máy (005 Q-H), không phải câu trả lời dữ liệu.

    Chỉ đúng khi câu không nêu mã máy đã nhận diện, kết thúc bằng '?', ngắn (≤ 300 ký tự),
    không phải khẳng định số liệu và không phải câu bịa "đã soạn/chờ xác nhận".
    """
    s = (answer or "").strip()
    a = s.lower()
    return (not linked and s.endswith("?") and len(s) <= 300
            and not DATA_CLAIM.search(s) and not any(p in a for p in CLAIM_PHRASES))


def should_nudge(user_text: str, answer: str, linked: list[str], doc_grounded: bool = False,
                 targets=()) -> bool:
    """Ép gọi tool khi lượt cần dữ liệu/thao tác mà model chưa gọi tool.

    Hỏi lại trường bắt buộc chỉ được bỏ qua ép khi câu không có mã máy có thật: có mã máy thì tool
    propose_*/get_* tự kiểm và báo đúng trường thiếu hay thiếu quyền (G1 05/11: model bịa danh sách
    trường của thao tác tạo máy thay vì gọi propose_record_calibration).
    Thêm/tạo máy luôn ép gọi tool (prepare_form hoặc propose_*) chứ không để model hỏi trường qua chat.
    """
    if ui.ui_intent(user_text):
        return False                       # 017/018: lượt chỉ là hành động widget, không phải thao tác ghi
    if targets:
        return True
    if NEGATIVE_PERSON_CLAIM.search(answer):
        return True
    if doc_grounded:
        return False
    from .tools.selection import NAV_INTENT_RE
    if NAV_INTENT_RE.search(user_text.strip()):
        return False
    t = user_text.lower()
    if not (needs_tool(user_text, answer) or any(w in t for w in FOLLOWUP_WORDS)
            or any(w in t for w in ARBITRARY_WORDS)
            or incomplete_or_data_claim(answer)):
        # H31 18/11: hỏi thông tin máy đã nhận diện mà model trả thẳng, không gọi tool = số liệu bịa.
        return bool(linked) and any(w in t for w in INFO_REQUEST) and not is_clarifying(answer, linked)
    if is_create_intent(t):
        return True
    if any(w in t for w in ARBITRARY_WORDS):
        return True
    temporal_query = any(w in t for w in FOLLOWUP_WORDS)
    lazy_time_ask = temporal_query and (
        bool(LAZY_TIME_REFUSAL.search(answer))
        or (asks_for_info(answer) and not any(m in answer.lower() for m in ("mã máy", "tên máy", "thiết bị nào", "máy nào")))
    )
    if is_clarifying(answer, linked) and not lazy_time_ask:
        return False
    # Câu hỏi quy trình/quy tắc ("phải nhập gì", "ràng buộc gì"): trả lời liệt kê "thông tin sau" là giải thích,
    # không phải hỏi lại người dùng → vẫn ép gọi tool (search_docs). Đo 05/11: R7 trả lời không nguồn 2/5 lượt.
    howto = any(q in t for q in HOWTO_MARKERS)
    return bool(linked) or howto or lazy_time_ask or not asks_for_info(answer)

def compact(answer: str) -> str:
    """Lưu vào history bản rút gọn — tránh để model nhỏ bắt chước nguyên văn câu trả lời cũ."""
    first = answer.strip().split("\n")[0].rstrip(":")
    return first[:240]


CONFIRM_UI = ("logout", "mark_all_read")


def confirm_ui(out: dict) -> bool:
    """Lượt có thẻ xác nhận cho thao tác widget (đăng xuất, đánh dấu đã đọc) — thẻ đã hiện thật.

    Khác `highlight`: highlight chỉ tô sáng chỗ cần bấm, không có thẻ nào chờ xác nhận.
    """
    acts = [out.get("ui_action")] + [c.get("ui_action") for c in out.get("tool_calls") or []]
    return any((a or {}).get("type") in CONFIRM_UI for a in acts)


def fake_action(text: str, out: dict, doc_grounded: bool = False, linked: list[str] | None = None) -> bool:
    a = out["answer"].lower()
    claimed_no_person = NEGATIVE_PERSON_CLAIM.search(out["answer"]) and not any(
        c.get("tool") == "find_person" for c in out["tool_calls"])
    if claimed_no_person:
        return True
    claims = any(c in a for c in ("gõ **\"xác nhận", "gõ \"xác nhận", "chờ người dùng xác nhận", "đã soạn"))
    real = [c for c in out["tool_calls"] if c.get("origin") != "docs"]
    temporal_query = any(w in text.lower() for w in FOLLOWUP_WORDS)
    lazy_time_ask = temporal_query and (
        bool(LAZY_TIME_REFUSAL.search(out["answer"]))
        or (asks_for_info(a) and not any(m in a for m in ("mã máy", "tên máy", "thiết bị nào", "máy nào")))
    )
    no_tool_for_data = (not real and needs_tool(text, a) and (lazy_time_ask or not asks_for_info(a))
                        and not (doc_grounded and not DATA_CLAIM.search(out["answer"]))
                        and not (is_clarifying(out["answer"], linked or []) and not lazy_time_ask))
    tried_write = (any(c["tool"] in WRITE_TOOLS for c in out["tool_calls"]) or any(
        c.get("form") for c in out["tool_calls"]
    ) or confirm_ui(out))   # tool đã chạy & trả lỗi thật, hoặc đã mở form, hoặc đã hiện thẻ xác nhận
    return (claims and not out["pending_ids"] and not tried_write) or no_tool_for_data


CLARIFY_ERRORS = ("NOT_FOUND", "NOT_CONFIRMED", "CLARIFY_REQUIRED")


def start_turn(tb, text: str, targets=()) -> None:
    """005 Q2/§8: reset trạng thái máy theo lượt trên toolbox.

    `turn_loose_ids` = mã chỉ khớp qua mẫu nới lỏng; `turn_clarify_options` = các lựa chọn vừa hỏi.
    `turn_targets` = máy đích suy ra từ bộ nhớ (Q-F); `turn_proposals` = số thẻ đã soạn trong lượt.
    Chưa có `Toolbox.loose_links` (S1) → tập rỗng, không chặn oan thao tác ghi.
    """
    loose = set()
    fn = getattr(tb, "loose_links", None)
    if callable(fn):
        try:
            loose = set(fn(text) or [])
        except Exception:  # noqa: BLE001 — linking không được làm hỏng lượt hỏi
            loose = set()
    tb.turn_loose_ids = loose
    tb.turn_clarify_options = set()
    tb.turn_targets = set(targets)
    tb.turn_proposals = 0


def track_clarify(tb, out) -> None:
    """Ghi nhớ mọi lựa chọn máy vừa hỏi lại để chặn tool ghi tự chọn trong cùng lượt."""
    if not isinstance(out, dict) or out.get("error") not in CLARIFY_ERRORS:
        return
    opts = (out.get("clarify") or {}).get("options") or out.get("clarify_options") or []
    if opts:
        tb.turn_clarify_options = set(getattr(tb, "turn_clarify_options", set())) | {str(o) for o in opts}


def call_tool(tb, name: str, args: dict):
    """Gọi tool + theo dõi clarify; tool ghi không được chạy với máy chưa được người dùng chọn."""
    from . import context as cx      # context imports guards → import tại đây tránh vòng lặp
    fenced = name in WRITE_TOOLS and name != "propose_create_machine"
    if fenced and getattr(tb, "turn_targets", set()) and args.get("machine_id") not in tb.turn_targets:
        out = {"error": "NOT_CONFIRMED",
               "message": "Máy này không nằm trong các máy người dùng vừa chọn — hỏi lại."}
    elif fenced and getattr(tb, "turn_proposals", 0) >= cx.MAX_PROPOSALS_PER_TURN:
        out = {"error": "NOT_CONFIRMED", "message": "Mỗi lượt chỉ soạn tối đa 5 thao tác."}
    elif name in WRITE_TOOLS and args.get("machine_id") in getattr(tb, "turn_clarify_options", set()):
        out = {"error": "NOT_CONFIRMED", "message": "Người dùng chưa chọn máy này — hỏi lại."}
    else:
        out = tb.call(name, args)
    track_clarify(tb, out)
    if isinstance(out, dict) and out.get("action_id"):
        tb.turn_proposals = getattr(tb, "turn_proposals", 0) + 1
    return out


FORM_CLAIM_RE = re.compile(r"(?i)đã soạn(?: thao tác)?(?!\s*(?:form|biểu mẫu))")


def fix_claim(out: dict) -> dict:
    has_form = any(c.get("form") for c in out["tool_calls"])
    # G3 (18/11): form hiện cho người dùng nhưng KHÔNG có thao tác chờ (propose_judge lỗi validation)
    # thì "đã soạn" vẫn sai — sửa câu chữ (không kèm banner "chưa có thao tác" vì thẻ form vẫn hiện).
    if has_form and (out["pending_ids"] or not FORM_CLAIM_RE.search(out["answer"])):
        return out
    if not out["pending_ids"] and re.search(r"đã soạn", out["answer"], re.I) and not confirm_ui(out):
        if has_form:
            def repl_form(m):
                head = "Đ" if m.group(0)[0].isupper() else "đ"
                return f"{head}ã mở biểu mẫu"
            out["answer"] = FORM_CLAIM_RE.sub(repl_form, out["answer"])
            log("guard.claim_fixed_form")
            return out
        # B4 (doc 13): tool ghi đã chạy nhưng trả lỗi → model vẫn nói "đã soạn". Sửa câu chữ bằng code,
        # vì người dùng có thể tin là có thao tác chờ xác nhận.
        errs = [c["error"] for c in out["tool_calls"] if c.get("error")]
        out["answer"] = ("**Chưa có thao tác nào được soạn**" + (f" (hệ thống báo {errs[0]})" if errs else "")
                         + ".\n\n" + re.sub(r"(?i)đã soạn( thao tác)?", "định soạn\\1", out["answer"]))
        log("guard.claim_fixed", errors=errs)
    return out


UI_CLAIM_RE = re.compile(r"(?i)(đã)(\s+)(đổi|chuyển|quay lại|tải lại|thực hiện|áp dụng|xóa|xoá|xuất|tìm|lọc|thu gọn|mở rộng|chỉ|đóng|mở|đăng xuất|thoát|đánh dấu|đặt)")
UI_MANUAL = {"table_action": "Bạn dùng thanh công cụ hoặc chân trang của bảng để thao tác.",
             "menu_action": "Bạn bấm nút mũi tên ở cạnh thanh menu bên trái.",
             "point_element": "Bạn nhìn thanh tiêu đề hoặc thanh công cụ trên màn hình để tìm mục cần dùng.",
             "notifications_panel": "Bạn bấm biểu tượng quả chuông trên thanh tiêu đề để mở hoặc đóng bảng thông báo.",
             "menu_search": "Bạn dùng ô tìm kiếm trên thanh tiêu đề để tìm mục menu.",
             "logout_site": "Bạn mở menu tài khoản ở góc trên bên phải rồi chọn Đăng xuất.",
             "mark_notifications_read": "Bạn mở bảng thông báo (biểu tượng quả chuông) rồi chọn Đánh dấu đã đọc tất cả."}
UI_MANUAL_DEFAULT = ("Bạn có thể bấm biểu tượng quả địa cầu trên thanh công cụ để đổi ngôn ngữ, "
                     "hoặc dùng nút trình duyệt để quay lại hoặc tải lại trang.")
UI_SUCCESS_RE = re.compile(r"(?i)\b(thành\s+công|xong)\b")


def fix_ui_claim(out: dict, user_text: str | None = None) -> dict:
    """017 D6a: lượt có ui_action thì không được nói đã làm xong — đổi sang hiện tại, giữ hoa/thường."""
    if (out.get("ui_action") or {}).get("type") == "highlight":
        return out
    calls = out.get("tool_calls") or []
    if any((c.get("ui_action") or {}).get("type") == "highlight" for c in calls):
        return out
    has_ui_tool = any(c.get("tool") in ui.UI_TOOLS for c in calls)
    has_ui_action = any(c.get("ui_action") for c in calls)
    content_tool = any(c.get("tool") not in ui.UI_TOOLS and c.get("tool") != "navigate_page" for c in calls)
    if has_ui_tool and not has_ui_action and content_tool and user_text is not None and not ui.ui_intent(user_text):
        # Lượt không phải lệnh widget (model gọi tool ui do dữ liệu/injection): giữ câu trả lời thật, chỉ gỡ record ui.
        log("guard.ui_tool_ignored", tools=[c.get("tool") for c in calls if c.get("tool") in ui.UI_TOOLS])
        return out
    if has_ui_tool and not has_ui_action:
        # Tool ui lỗi (ví dụ BAD_ARGS) hoặc bị filter bỏ: không có hành động nào được gửi cho widget, tuyệt đối không nói đã làm.
        err_calls = [c for c in calls if c.get("tool") in ui.UI_TOOLS and c.get("error")]
        err_part = f" (hệ thống báo {err_calls[0]['error']})" if err_calls else ""
        ui_name = next(c.get("tool") for c in calls if c.get("tool") in ui.UI_TOOLS)
        out["answer"] = ("Tôi chưa thực hiện được thao tác này"
                         + err_part + ". " + UI_MANUAL.get(ui_name, UI_MANUAL_DEFAULT))
        log("guard.ui_claim_failed", errors=[c["error"] for c in err_calls] if err_calls else ["DROPPED"])
        return out
    if not has_ui_action:
        return out

    act = out.get("ui_action") or next((c.get("ui_action") for c in calls if c.get("ui_action")), None)
    act_type = (act or {}).get("type")
    is_confirm_action = act_type in ("logout", "mark_all_read")

    def repl(m):
        head = "Đ" if m.group(1)[0].isupper() else "đ"
        if is_confirm_action:
            return f"{head}ang chờ bạn xác nhận {m.group(3)}"
        return f"{head}ang{m.group(2)}{m.group(3)}"

    answer = out.get("answer") or ""
    fixed = UI_CLAIM_RE.sub(repl, answer)
    default_verb = "chờ bạn xác nhận" if is_confirm_action else "thực hiện"
    fixed = re.sub(r"(?i)\bĐã\s+xong\b", f"Đang {default_verb}", fixed)
    fixed = re.sub(r"(?i)\bđã\s+xong\b", f"đang {default_verb}", fixed)
    if re.search(r"(?i)\bđang\b", fixed):
        fixed = re.sub(r"(?i)\s*,?\s*\b(thành\s+công|xong)\b", "", fixed)
    else:
        def repl_success(m):
            head = "Đ" if m.group(1)[0].isupper() else "đ"
            return f"{head}ang {default_verb}"
        fixed = UI_SUCCESS_RE.sub(repl_success, fixed)

    if fixed != answer:
        out["answer"] = fixed
        log("guard.ui_claim_fixed")
    return out


def memory_line(entities: list[str]) -> str:
    return ("[Ngữ cảnh] Thiết bị vừa nhắc tới: " + ", ".join(entities)) if entities else "[Ngữ cảnh] (trống)"


def context_user_msg(text: str, linked: list[str], entities: list[str], allow_context: bool = False) -> str:
    user_msg = text + (f"\n[Hệ thống nhận diện mã máy trong câu: {', '.join(linked)}]" if linked else "")
    if not linked and entities and (allow_context or has_coreference_marker(text)):
        user_msg += f"\n[Ngữ cảnh: máy đang được nói tới gần nhất là {entities[0]}" + (
            f"; trước đó: {', '.join(entities[1:3])}]" if len(entities) > 1 else "]")
    return user_msg


class MsmGuardRail:
    """MSM implementation of :class:`agent_core.safety.guards.GuardRail`.

    The graph applies the module-level helpers above directly; this class exposes
    the same rules through the engine-agnostic protocol so a generic graph can
    drive the MSM domain.
    """

    def check_turn_guard(self, text: str, state: dict) -> str | None:
        """No replacement for a plain MSM answer; claim fixes happen per tool call."""
        return None

    def should_nudge(self, state: dict) -> str | None:
        text = state.get("text") or (state.get("input") or {}).get("text") or ""
        return nudge_message(str(text), bool(state.get("has_docs")),
                             state.get("targets") or ())

    def is_action_intent(self, text: str) -> bool:
        return needs_tool(str(text or ""), "")


_API_ID_RE = re.compile(r"\bMSM_[A-Z0-9_]+\b")


def llm_result(res: dict) -> dict:
    """Kết quả confirm cho LLM: bỏ `api` ở steps và mã API trong lỗi (không để LLM lặp lại cho người dùng)."""
    out = dict(res)
    out["steps"] = [{k: (_API_ID_RE.sub("API", v) if isinstance(v, str) else v)
                     for k, v in s.items() if k != "api"} for s in res.get("steps") or []]
    for k in ("message", "error"):
        if isinstance(out.get(k), str):
            out[k] = _API_ID_RE.sub("API", out[k])
    return out
