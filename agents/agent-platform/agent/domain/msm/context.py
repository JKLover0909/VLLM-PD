"""006: bộ nhớ thực thể, giải đồng tham chiếu, nhận diện lượt thao tác —
dùng chung cho graph và Agent cũ."""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Iterable

from agent_core.resolution.context import ENTITY_TTL
from agent_core.resolution.context import advance_active as _advance_active
from agent_core.resolution.context import advance_entities as _advance_entities
from agent_core.resolution.context import dedupe, merge_entities as _merge_entities
from agent_core.resolution.ordinal import resolve_ordinals as _resolve_ordinals

from .guards import CERT_WRITE, CORRECTION_MARKERS, HOWTO_MARKERS, has_doc_question, is_create_intent
from .tools import WRITE_TOOLS

ENTITY_CAP = 6
ACTIVE_CAP = 15
ACTIVE_TTL = 3
MAX_PROPOSALS_PER_TURN = 5
LIST_TOOLS = frozenset({"search_machines", "get_calibration_plan", "get_msa_plan",
                        "get_daily_digest", "get_stuck_items"})
WRITE_VERBS = ("cập nhật", "sửa", "đổi", "thay đổi", "thêm", "gán", "đặt", "nhập", "ghi nhận", "xóa", "xoá",
               "chuyển", "phán định", "kích hoạt", "lưu trữ", "khôi phục", "soạn", "làm ngay", "làm luôn")
ASK_WHICH = "Bạn đang nói tới máy nào? Cho tôi mã máy nhé."
ASK_COUNT = "Bạn muốn chọn {n} máy nào trong {k} máy: {ids}?"
ASK_PICK = "Bạn muốn thực hiện cho máy nào: {ids}? Nói \"cả {k}\" nếu áp dụng cho tất cả."
ASK_OUT_OF_RANGE = ("Bạn đã chọn số thứ tự nằm ngoài danh sách {k} máy ({ids}). "
                    "Vui lòng chọn từ 1 đến {k}.")
NUMBERS = {"hai": 2, "ba": 3, "bốn": 4, "năm": 5}
ORDINAL_NOUNS = ("máy", "thiết bị", "con", "cái")

_NUM = r"(\d|hai|ba|bốn|năm)"
_DEM = r"(?:đó|đấy|ấy|này|trên)"
_NOUN = r"(?:máy|thiết bị)"
_B0, _B1 = r"(?<!\w)", r"(?!\w)"
_COUNT1 = re.compile(_B0 + r"(?:cả\s+)?" + _NUM + r"\s+" + _NOUN + r"\s+" + _DEM + _B1)
_COUNT2 = re.compile(_B0 + r"cả\s+" + _NUM + r"(?=\s*(?:máy|thiết bị|luôn|nhé|nha|đi|,|\.|!|\?|$))")
_ALL = re.compile(_B0 + r"(?:(?:các|những)\s+" + _NOUN + r"\s+" + _DEM + r"|cả\s+mấy\s+máy)" + _B1)
_SINGLE = re.compile(_B0 + _NOUN + r"\s+(?:đó|đấy|ấy|này)" + _B1)
_PRONOUN = re.compile(_B0 + r"nó" + _B1)

_REASONS = {"VALIDATION": "thiếu hoặc sai thông tin", "FORBIDDEN": "không có quyền",
            "NOT_CONFIRMED": "chưa xác nhận máy", "NOT_FOUND": "không tìm thấy máy"}


@dataclass(frozen=True)
class Resolution:
    ids: tuple[str, ...] = ()
    marker: str | None = None      # "count" | "all" | "single" | "pronoun" | "ordinal" | "fallback" | None
    marker_text: str = ""          # matched substring of the original text ("" for fallback/linked)
    derived: bool = False          # ids came from memory, not from the text
    unresolved: bool = False
    ask: str = ""                  # set iff unresolved
    carried_intent: str = ""       # Q-E pending intent applied this turn
    new_pending_intent: str = ""   # set when this turn asks ASK_PICK in the action fallback
    apply_intent: bool = False

    @property
    def is_action(self) -> bool:
        return bool(self.carried_intent)


def _is_correction(t: str) -> bool:
    return (any(re.search(_B0 + re.escape(m) + _B1, t) for m in CORRECTION_MARKERS)
            or bool(re.match(r"\s*là\s+máy" + _B1, t)))


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


def _dedup(ids) -> list[str]:
    return dedupe(ids)


def _join(ids) -> str:
    ids = list(ids)
    if not ids:
        return ""
    if len(ids) == 1:
        return ids[0]
    return ", ".join(ids[:-1]) + " hay " + ids[-1]


def entities_from_output(tool: str, out) -> list[str]:
    """Mã máy trong bảng kết quả list tool; rỗng với mọi thứ khác."""
    if tool not in LIST_TOOLS or not isinstance(out, dict):
        return []
    view = out.get("_view")
    if not isinstance(view, dict):
        return []
    columns = view.get("columns")
    if not columns or columns[0] != "Mã máy":
        return []
    rows = view.get("rows") or []
    return _dedup(str(r[0]) for r in rows if r and r[0])


def merge_entities(entities: list[str], new_ids: list[str]) -> list[str]:
    """new_ids (giữ thứ tự, bỏ trùng) trước, rồi tới entities cũ; tối đa ENTITY_CAP."""
    return _merge_entities(entities, new_ids, cap=ENTITY_CAP)


def after_turn(entities: list[str], active_set: list[str], active_age: int,
               calls: list[dict], used_active: bool) -> tuple[list[str], list[str], int]:
    """Cập nhật bộ nhớ thực thể + active set sau một lượt (design Q-C)."""
    ents = list(entities)
    last_list: list[str] | None = None
    for c in calls:
        ids = list(c.get("entities") or [])
        if ids:
            last_list = ids
        skip_args = bool(c.get("clarify")) or c.get("error") in ("NOT_FOUND", "NOT_CONFIRMED", "DUPLICATE")
        mid = None if skip_args else (c.get("args") or {}).get("machine_id")
        new = ids + ([mid] if mid else [])
        ents = merge_entities(ents, new)

    active, age = _advance_active(last_list, active_set, active_age, used_active,
                                  cap=ACTIVE_CAP, ttl=ACTIVE_TTL)
    return ents, active, age


def advance_entities(entities: list[str], entity_age: int, calls: list[dict],
                     linked: Iterable[str] = (), targets: Iterable[str] = ()) -> tuple[list[str], int]:
    """Cập nhật TTL bộ nhớ thực thể: có nhắc/gọi thành công → age=0; im lặng quá ENTITY_TTL → xoá."""
    mentioned: list[str] = []
    for c in calls:
        if c.get("error") or c.get("clarify"):
            continue
        mentioned.extend(c.get("entities") or [])
        mid = (c.get("args") or {}).get("machine_id")
        if mid:
            mentioned.append(mid)
    mentioned.extend(linked)
    mentioned.extend(targets)
    return _advance_entities(mentioned, entities, entity_age, cap=ENTITY_CAP, ttl=ENTITY_TTL)


def is_action_turn(text: str) -> bool:
    """Lượt thao tác: có động từ ghi, không phải câu hỏi hướng dẫn (design Q-H)."""
    t = _norm(text)
    if t.rstrip().endswith("?") or has_doc_question(text):
        return False
    if any(m in t for m in HOWTO_MARKERS):
        return False
    return any(re.search(_B0 + re.escape(v) + _B1, t) for v in WRITE_VERBS)


def _count_n(s: str) -> int:
    return int(s) if s.isdigit() else NUMBERS[s]


def _ordinal_hit(text: str, active_set: list[str]) -> tuple[list[str], bool] | None:
    """Chọn máy theo thứ tự ("máy 2", "2 máy đầu") trong danh sách vừa hiển thị."""
    if not active_set:
        return None
    ids, out_of_range = _resolve_ordinals(text, active_set, nouns=ORDINAL_NOUNS)
    return (ids, out_of_range) if ids or out_of_range else None


def resolve_turn(text: str, linked: list[str], entities: list[str], active_set: list[str],
                 screen_id: str | None = None, pending_intent: str = "") -> Resolution:
    """Giải "2 máy đấy"/"cả 2"/"máy đó"/"nó", chọn theo thứ tự và fallback thao tác (design Q-E)."""
    t = _norm(text)
    if linked:
        apply = (
            bool(pending_intent)
            and (is_action_turn(text) or _is_correction(t))
            and not t.rstrip().endswith("?")
            and not has_doc_question(text)
            and len(linked) == 1
        )
        return Resolution(
            ids=tuple(linked),
            carried_intent=pending_intent if apply else "",
            apply_intent=apply,
        )

    action = is_action_turn(text) or bool(pending_intent)

    pool = list(active_set)
    ppool = list(active_set) or list(entities)
    marker: str | None = None
    marker_text = ""
    ids: tuple[str, ...] = ()
    unresolved = False
    ask = ""
    derived = False
    new_pending_intent = ""

    m = _COUNT1.search(t) or _COUNT2.search(t)
    if not m:
        m = re.search(_B0 + r"cả\s+" + _NUM + r"(?=\s*(?:" + "|".join(WRITE_VERBS) + r"))", t)
    if m:
        marker = "count"
        marker_text = m.group(0)
        n = _count_n(m.group(1))
        if len(pool) == n:
            ids = tuple(pool)
        elif not action:
            if pool:
                ids = tuple(pool)
            else:
                return Resolution()
        else:
            if not pool:
                unresolved, ask = True, ASK_WHICH
            else:
                unresolved, ask = True, ASK_COUNT.format(n=n, k=len(pool), ids=_join(pool))
    elif (m := _ALL.search(t)):
        marker = "all"
        marker_text = m.group(0)
        if 1 <= len(pool) <= 5:
            ids = tuple(pool)
        elif not action:
            if pool:
                ids = tuple(pool)
            else:
                return Resolution()
        else:
            if not pool:
                unresolved, ask = True, ASK_WHICH
            else:
                unresolved, ask = True, ASK_PICK.format(ids=_join(pool), k=len(pool))
    elif (m := _SINGLE.search(t)):
        marker = "single"
        marker_text = m.group(0)
        if screen_id:
            ids = (screen_id,)
        elif entities:
            ids = (entities[0],)
        else:
            if not action:
                return Resolution()
            unresolved, ask = True, ASK_WHICH
    elif (m := _PRONOUN.search(t)) and len(ppool) == 1:
        marker = "pronoun"
        marker_text = m.group(0)
        ids = tuple(ppool)
    elif (ord_hit := _ordinal_hit(t, pool)):
        marker = "ordinal"
        ord_ids, out_of_range = ord_hit
        if out_of_range:
            unresolved = True
            ask = ASK_OUT_OF_RANGE.format(k=len(pool), ids=_join(pool))
        else:
            ids = tuple(ord_ids)
    elif (is_action_turn(text) and not is_create_intent(text) and not CERT_WRITE.search(text)
          and active_set):
        marker = "fallback"
        if len(active_set) == 1:
            ids = tuple(active_set)
        else:
            unresolved = True
            ask = ASK_PICK.format(ids=_join(active_set), k=len(active_set))
    elif (is_action_turn(text) and not is_create_intent(text) and not CERT_WRITE.search(text)
          and not linked and not active_set):
        new_pending_intent = text.strip()

    if unresolved:
        new_pending_intent = pending_intent or text.strip()

    if ids and not unresolved:
        derived = True
    carried = pending_intent if pending_intent and ids and not unresolved else ""
    return Resolution(ids=ids, marker=marker, marker_text=marker_text, derived=derived,
                      unresolved=unresolved, ask=ask, carried_intent=carried,
                      new_pending_intent=new_pending_intent)


def turn_targets(res: Resolution, text: str) -> list[str]:
    """Máy đích của lượt này (chỉ id suy ra từ bộ nhớ trên lượt thao tác)."""
    if (res.derived or res.apply_intent) and res.ids and (is_action_turn(text) or res.carried_intent):
        return list(res.ids)
    return []


def context_hint(res: Resolution) -> str:
    """Dòng [Hệ thống: ...] chèn sau context_user_msg; rỗng khi không suy ra id."""
    if not (res.derived or res.apply_intent) or not res.ids:
        return ""
    if res.marker_text:
        body = f'[Hệ thống: "{res.marker_text}" = các máy {", ".join(res.ids)}'
    else:
        body = f"[Hệ thống: yêu cầu áp dụng cho máy {', '.join(res.ids)}"
    if res.carried_intent:
        body += f' — yêu cầu trước: "{res.carried_intent}"'
    if res.apply_intent:
        body += ". Gọi propose_* tiếp yêu cầu trước cho máy này, không hỏi lại mã máy."
    return body + "]"


def compose_partial(answer: str, targets: list[str], calls: list[dict]) -> str:
    """Nối các dòng nêu máy chưa soạn được / chưa thử soạn vào câu trả lời (design Q-L)."""
    if not targets:
        return answer
    writes = [c for c in calls if c.get("tool") in WRITE_TOOLS]
    if not writes:
        return answer
    lines: list[str] = []
    for t in targets:
        w = [c for c in writes if (c.get("args") or {}).get("machine_id") == t]
        if not w:
            lines.append(f"Chưa soạn thao tác cho máy {t}.")
        elif all(c.get("error") for c in w):
            err = w[-1].get("error")
            lines.append(f"Chưa soạn được cho máy {t}: {_REASONS.get(err, err)}")
    if not lines:
        return answer
    return answer.rstrip() + "\n\n" + "\n".join(lines)
