"""Deterministic tool planning for 5M1E count/list/search questions (no LLM)."""
from __future__ import annotations

import re
import unicodedata
from typing import Any, Mapping

from agent_core.routing import CallSpec, tool_calls

from . import catalog as catalog_module
from .context import resolve_followup
from .guards import report_id
from .text import fold

MAX_COUNT_CALLS = 3
_MANAGE_CODE = re.compile(r"\b[a-z]{2}-[a-z]\d{2}-\d{4}-\d{2}\b")
_CAPABILITY = re.compile(
    r"\bban\s+(?:co the|lam duoc|giup duoc|ho tro duoc)\b|\blam duoc gi\b|\bco the lam gi\b"
)
_COUNT = re.compile(r"\b(?:dem|thong ke|bao nhieu|so luong|tong so)\b")
# A3: the overview question routes to get_overview; "tổng quan theo bộ phận" stays with the group rule.
_OVERVIEW = re.compile(r"\b(?:tong quan|overview|dashboard)\b")
_COUNT_SCOPE = re.compile(r"\bbao cao\b|\btheo\b")
_TOTAL = re.compile(r"\b(?:bao nhieu|so luong|tong so)\s+bao cao\b")
_GROUPS = (
    ("change_type", re.compile(r"\b(?:loai thay doi|change type)\b")),
    ("department", re.compile(r"\b(?:bo phan|phong ban|cong doan)\b")),
    ("drbfm", re.compile(r"\bdrbfm\b")),
    ("customer_report", re.compile(r"\bkhach hang\b")),
    ("waiting_step", re.compile(r"\bbuoc\b")),
    ("rank", re.compile(r"(?<!khach )\bhang\b")),
)
_LIST = re.compile(r"\b(?:bao cao|danh sach|liet ke)\b")
# Filter values and the words that name each filter.
_RANK = re.compile(r"(?<!khach )\bhang\s+([a-z])\b")
_RANK_WORD = re.compile(r"(?<!khach )\bhang\b")
_DEPARTMENT = re.compile(r"\b(?:bo phan|phong ban|cong doan)\s+(?:ma\s+)?([a-z]\d{2})\b")
_DEPARTMENT_WORD = re.compile(r"\b(?:bo phan|phong ban|cong doan)\b")
_CHANGE_TYPE = re.compile(r"\bloai thay doi\s+(?:so\s+)?(\d{1,2})\b")
_CHANGE_TYPE_WORD = re.compile(r"\b(?:loai thay doi|change type)\b")
_STEP = re.compile(r"\bbuoc\s+(?:so\s+)?(\d{1,3})\b")
_STEP_WORD = re.compile(r"\bbuoc\b")
_STEP_NAME = re.compile(r"\bten\b")
_STATUS = (
    ("2", re.compile(r"\b(?:da xong|hoan thanh)\b")),
    ("3", re.compile(r"\bbo qua\b")),
    ("0", re.compile(r"\bchua toi\b")),
    ("1", re.compile(r"\bdang cho\b")),
)
_GROUP_PHRASE = re.compile(
    r"\btheo\s+(?:hang|bo phan|phong ban|cong doan|loai thay doi|change type|drbfm|khach hang|bao khach hang|buoc)\b"
)
_UNSUPPORTED = re.compile(r"\bdrbfm\b|\bkhach hang\b|\bthang\s+\d|\bnam\s+\d{4}|\bngay\s+\d")
_KEYWORD = re.compile(
    r"\b(?:tim|tra cuu)\s+(?:cac\s+)?bao cao\s+(?:ve|co noi dung|lien quan den|lien quan toi|lien quan)\s+(.+)$"
    r"|\btim\s+(?:kiem\s+)?(?:theo\s+)?tu khoa\s+(.+)$"
)
_NEWEST = re.compile(r"\bmoi nhat\b")
_BROAD_LIST = re.compile(r"\b(?:xem|danh sach|liet ke)\s+(?:cac\s+)?bao cao\b")
_BROAD_WAITING = re.compile(r"\bdang cho\b|\bcan\s+(?:toi\s+)?xu ly\b")
_KW_STRIP = " \t\"'?.!,:;"
# D14: qualifiers that no planned call applies. When one is present the planner routes nothing.
_UNAPPLIED = (
    re.compile(r"\bthang\s+(?:\d{1,2}|nay|truoc)\b|\bnam\s+(?:\d{4}|nay|truoc|ngoai)\b"
               r"|\bngay\s+\d|\btuan\s+(?:nay|truoc)\b"),
    re.compile(r"\bphat hanh\b"),
    re.compile(r"\bhoac\b"),
    re.compile(
        r"\b(?:hang\s+[a-z]|(?:bo phan|phong ban)\s+(?:ma\s+)?[a-z]\d{2}"
        r"|loai thay doi\s+(?:so\s+)?\d{1,2}|buoc\s+(?:so\s+)?\d{1,3})"
        r"\s*(?:,|\bva\b)\s*(?:[a-z]\d{2}|[a-z]|\d{1,3})\b"
    ),
)
_NEWEST_SCOPE = re.compile(
    r"\d|(?<!khach )\bhang\b|\bbo phan\b|\bphong ban\b|\bloai thay doi\b|\bbuoc\b|\bdrbfm\b|\bkhach hang\b"
)
_STATUS_ANY = re.compile(r"\b(?:da xong|hoan thanh|bo qua|chua toi|dang cho)\b")
_THEO_STEP = re.compile(r"\btheo\s+buoc\b")
_NEGATED_STATUS = re.compile(
    r"\b(?:chua|khong|ko|chang)\s+(?:duoc\s+)?(?:hoan thanh|xong|xu ly|duyet|bo qua|dang cho|cho)\b"
)
# S10 D31: "chưa hoàn thành / chưa xong bước N" = waiting (1) or not reached (0) at step N.
_NOT_DONE_STEP = re.compile(
    r"^(?:liet ke |danh sach |xem |dem |co bao nhieu )?(?:cac |nhung )?bao cao(?: nao)? "
    r"chua (?:duoc )?(?:hoan thanh|xong) (?:o )?buoc (?:so )?(\d{1,2})$"
)
# D16 keyword end. Trailing particles are matched on the lowercase text WITH diacritics, so "ạ", "đi",
# "nhé" never hit the letter "a", "di" or "nhe" inside a real keyword ("Line A", "máy hàn di động").
_RAW_TAIL = re.compile(r"(?:\s+(?:ạ|à|đi|nhé|nhe|nha|nhá|với|nhỉ|hả))+[\s?.!]*$")
# After a request word only filler may follow; anything else means the keyword is not clean.
_KW_CUT = re.compile(r"\s(?:giup|gium)\b")
_KW_FILLER = frozenset(
    "minh toi em anh chi ban voi nhe nha a di nhi ha cai nay nhanh chut duoc khong ko".split()
)
_KW_REFUSE = re.compile(
    r"(?<!khach )\bhang\b|\bbo phan\b|\bphong ban\b|\bloai thay doi\b|\bbuoc\b|\bcua\b|\bva\b"
)
_SCOPE_RESET = re.compile(r"\btat ca\b|\btoan bo\b|\bmoi bo phan\b")
# S9: "which group has the most reports [with filters]" and "count reports [filters] by group".
# C1: "công đoạn" names the same Department (process) catalog as "bộ phận/phòng ban".
_GROUP_WORDS = r"(?P<group>bo phan|phong ban|cong doan|(?<!khach )hang|loai thay doi|buoc)"
_GROUP_ASK = re.compile(r"^(?:cho (?:toi|minh) biet |xem )?" + _GROUP_WORDS + r" nao\b(?P<rest>.*)$")
_GROUP_BY_PHRASE = re.compile(
    r"^(?:dem|thong ke|so luong) (?:cac )?bao cao\b(?P<pre>.*?)\btheo "
    r"(?P<group>bo phan|phong ban|cong doan|hang|loai thay doi|buoc(?: dang cho)?)\b(?P<rest>.*)$"
)
_GROUP_FIELD = {"bo phan": "department", "phong ban": "department", "cong doan": "department",
                "hang": "rank",
                "loai thay doi": "change_type", "buoc": "waiting_step", "buoc dang cho": "waiting_step"}
# "kẹt" folds to "ket", like "kết": the raw text (with diacritics) decides, or "bị/đang ket" not followed
# by "quả/thúc/luận".
_WAITING_RAW = re.compile(r"kẹt|ùn ứ|tồn đọng|bị treo")
_WAITING = re.compile(
    r"\b(?:bi|dang) ket\b(?! (?:qua|thuc|luan))|\bdang cho(?: xu ly)?\b|\bcho xu ly\b|\bcan xu ly\b"
    r"|(?<=bao cao )cho(?= nhat\b)"
)
_WAITING_WORDS = re.compile(
    r"\b(?:(?:bi|dang) )?ket\b(?! (?:qua|thuc|luan))|\b(?:bi |dang )?(?:un u|ton dong)\b|\bbi treo\b"
    r"|\bdang cho(?: xu ly)?\b|\bcho xu ly\b|\bcan xu ly\b|(?<=bao cao )cho(?= nhat\b)"
)
_GROUP_REFUSE = re.compile(r"\b(?:da xong|hoan thanh|bo qua|chua toi|bao lau|may ngay|tu bao gio)\b")
# S10 D29: "chậm/lâu nhất" in a group question is answered with the waiting count; the tool note and
# prompt rule 15 say the data has no waiting time.
_SLOW = re.compile(r"\b(?:dang )?(?:xu ly |cho )?(?:cham|lau)(?: nhat)?\b")
_GROUP_FILLER = frozenset("dang co nhieu nhat it bao cao cac nhung la cua".split())
# B1: narrow summary questions route to summarize_report; intents must not import tools,
# so SUMMARY_LIMIT repeats lookup.SUMMARY_LIMIT.
SUMMARY_LIMIT = 5
_SUMMARY_ID = re.compile(r"^(?:hay |cho (?:toi|minh) )?tom tat (?:lai )?(?:bao cao |ho so )?"
                         r"(pcb_5m1e_\d{8}_\d{4}|[a-z]{2}-[a-z]\d{2}-\d{4}-\d{2})$")
_SUMMARY_BATCH = re.compile(r"^(?:hay |cho (?:toi|minh) )?tom tat (\d{1,2}) bao cao (?P<mid>.*?) ?moi nhat$")
_PROGRESS = re.compile(r"\bda (?:di )?qua (?:nhung |cac )?buoc nao\b|\bcon thieu (?:nhung |cac )?buoc nao\b")
_SUMMARY_FOLLOW = re.compile(r"^tom tat (?:lai )?(?:bao cao|cai) (?:do|nay|tren|vua roi)$")
# B1 review: owner-relevant status phrasings around an explicit id also summarize; questions that
# need another tool (detail, timeline, approver, codes, similar) stay refused.
_SUMMARY_ABOUT_TAIL = re.compile(r"\b(?:dang the nao|ra sao|xong chua|toi dau roi|con bao nhieu buoc)\b")
_SUMMARY_ABOUT_HEAD = re.compile(r"^(?:hay |cho (?:toi|minh) )?(?:noi )?ngan gon ve ")
_SUMMARY_REFUSE = re.compile(
    r"\bchi tiet\b|\bmoc thoi gian\b|\bai duyet\b|\bnguoi duyet\b"
    r"|\bma (?:bo phan|loai thay doi|cua)\b|\bbuoc nao\b|\btuong tu\b|\bso sanh\b"
)
_SUMMARY_FILLER = frozenset("cua cac nhung".split())
# B4: "bước 16 đang chờ ở những bộ phận nào" -> one count_reports over departments.
_STEP_WHERE = re.compile(r"^buoc (?:so )?(\d{1,2}) (?:dang )?cho (?:o )?(?:nhung |cac )?(?:bo phan|phong ban) nao$")
# C12: how-to/workflow questions route to the user guide (knowledge/fivem1e, search_guide).
_GUIDE_Q = re.compile(
    r"\blam sao\b"
    r"|\bquy trinh\b"
    r"|\bcach (?:tao|luu|gui|duyet|tu choi|xoa|sua)\b"
    r"|\b(?:tao moi|luu|gui|duyet|tu choi|xoa|sua) (?:thong tin )?bao cao\b"
)
# C14: the web's Handling/Done tabs (E3): "đang xử lý" = still waiting at a step;
# "đã xong/hoàn thành" = no waiting step left. No step numbers, groups or filters here:
# those questions keep their existing routes.
_HANDLING_Q = re.compile(r"\bdang (?:duoc )?xu ly\b")
_DONE_Q = re.compile(r"\bda (?:xong|hoan thanh)\b|\bhoan thanh\b")
# Tier B catalog routes: only when the catalog key is set, else today's web path runs.
_INSIGHT_DIVISION_GROUP = frozenset({"bo phan", "phong ban"})
_BOTTLENECK_Q = re.compile(
    r"\b(?:diem nghen|bottleneck)\b"
    r"|\b(?:buoc|cong doan)\b[^.?!]*\b(?:bi |dang )?(?:ket|un u|ton dong)\b"
    r"|\bket nhat\b"
)
_STALE_MARK = (
    r"\blau (?:khong )?(?:cap nhat|hoat dong)\b|\blau nhat\b|\bcham nhat\b|\bbo quen\b"
    r"|\b(?:bi |dang )?(?:ket|un u|ton dong)\b"
)
_STALE_Q = re.compile(
    r"\bbao cao\b[^.?!]*" + _STALE_MARK + r"|" + _STALE_MARK + r"[^.?!]*\bbao cao\b"
    r"|^\s*" + _STALE_MARK
)
# C13: field-meaning asks ("Report_Rank nghĩa là gì", "trường Approve_Changes_2 là gì").
_FIELD_MEANING_Q = re.compile(r"\b(?:nghia la gi|la gi)\b")
_FIELD_TOKEN = re.compile(r"\b[a-z][a-z0-9]*(?:_[a-z0-9]+)+\b")
_FIELD_WORD = re.compile(r"\btruong\b")
# C11: explicit search-bar field words followed by a value token (folded text).
_VALUE_TOKEN = r"([a-z0-9][a-z0-9._-]*)"
_FIELD_VALUE_Q = (
    (re.compile(r"\blot(?:_id)?\s+" + _VALUE_TOKEN), "Lot_Id"),
    (re.compile(r"\bmaker\s+" + _VALUE_TOKEN), "Maker"),
    (re.compile(r"\bma san pham(?: ap dung)?\s+" + _VALUE_TOKEN), "Applicable_Product_Code"),
    (re.compile(r"\breport_rank\s+" + _VALUE_TOKEN), "Report_Rank"),
)
# C6: month-over-month volume asks ("tháng này so với tháng trước").
_VOLUME_Q = re.compile(
    r"\bthang nay\b[^.?!]*\bthang truoc\b|\bthang truoc\b[^.?!]*\bthang nay\b"
    r"|\bso voi thang\b|\bxu huong\b|\btrend\b"
)


def _web_read_calls(question: str, folded: str) -> list[dict[str, Any]] | None:
    """C11/C13 routes that need no catalog; None keeps the other rules.

    "nghĩa là gì" next to a field token or the word "trường" explains the field; an explicit
    search-bar field word with a value (lot, maker, mã sản phẩm, report_rank) searches the
    user's rows by that field. Report ids, capability asks and keyword searches keep their
    existing routes.
    """
    if report_id(question) or _MANAGE_CODE.search(folded):
        return None
    if _CAPABILITY.search(folded) or _KEYWORD.search(folded):
        return None
    if _FIELD_MEANING_Q.search(folded):
        token = _FIELD_TOKEN.search(folded)
        if token:  # "trường Department là gì" has no token: fall through to the other rules
            return [_spec("explain_field", {"field": token.group(0)})]
    for rx, field in _FIELD_VALUE_Q:
        match = rx.search(folded)
        if match:
            return [_spec("search_by_field", {"field": field, "value": match.group(1)})]
    return None


def _insight_calls(question: str, folded: str) -> list[dict[str, Any]] | None:
    """Tier B catalog routes (design rev1): None keeps today's web path.

    None when the catalog is off, the question names a report, is a keyword search/capability
    ask, or carries a concrete filter value (those keep their web routes). Otherwise:
    "bộ phận nào ..." asks go to the division workload; "kẹt/điểm nghẽn" about a step to the
    bottleneck ranking; "kẹt/lâu nhất/chậm nhất" about reports to the stale list.
    """
    if not catalog_module.enabled():
        return None
    if report_id(question) or _MANAGE_CODE.search(folded):
        return None
    if _CAPABILITY.search(folded) or _KEYWORD.search(folded):
        return None
    # C5: "bước N là gì / bước N tên là gì" names the step, before the filter guard.
    step = _STEP.search(folded)
    if step and (_STEP_NAME.search(folded) or _FIELD_MEANING_Q.search(folded)):
        n = int(step.group(1))
        if 1 <= n <= 30:
            return [_spec("get_step_info", {"step_id": n})]
    if any(rx.search(folded) for rx in (_RANK, _DEPARTMENT, _CHANGE_TYPE, _STEP)):
        return None
    ask = _GROUP_ASK.search(folded)
    if ask and ask.group("group") in _INSIGHT_DIVISION_GROUP:
        return [_spec("get_division_workload", {})]
    if _BOTTLENECK_Q.search(folded):
        return [_spec("get_bottleneck_steps", {})]
    if _STALE_Q.search(folded):
        return [_spec("get_stale_reports", {})]
    if _VOLUME_Q.search(folded):
        return [_spec("get_volume_trend", {"months": 2})]
    return None


def _guide_call(question: str, folded: str) -> list[dict[str, Any]] | None:
    """C12: the search_guide spec for a how-to/workflow question; None when it is not one."""
    if not _GUIDE_Q.search(folded):
        return None
    if _KEYWORD.search(folded):  # "tìm báo cáo về quy trình ép" stays a keyword search
        return None
    if report_id(question) or _MANAGE_CODE.search(folded):
        return None  # "Ai duyệt báo cáo <id>?" stays with the report tools (refused)
    return [_spec("search_guide", {"query": question.strip()})]


def _completed_tabs_call(folded: str) -> list[dict[str, Any]] | None:
    """C14: count_reports(waiting=True/False) for the web's Handling/Done tab counts.

    None when the question is not a plain report count/list with a status word (group
    questions, filters, step numbers and negations keep their existing routes);
    [] when both statuses appear (ambiguous).
    """
    if not ("bao cao" in folded and (_COUNT.search(folded) or _LIST.search(folded))):
        return None
    if (_STEP.search(folded) or _THEO_STEP.search(folded) or _GROUP_ASK.search(folded)
            or _GROUP_BY_PHRASE.search(folded) or _NEGATED_STATUS.search(folded)):
        return None
    if _RANK.search(folded) or _DEPARTMENT.search(folded) or _CHANGE_TYPE.search(folded):
        return None
    handling = bool(_HANDLING_Q.search(folded))
    done = bool(_DONE_Q.search(folded))
    if handling and done:
        return []
    if handling:
        return [_spec("count_reports", {"waiting": True})]
    if done:
        return [_spec("count_reports", {"waiting": False})]
    return None


def _spec(tool: str, args: dict[str, Any]) -> dict[str, Any]:
    return {"tool": tool, "args": args}


def _one(rx: re.Pattern[str], folded: str) -> tuple[str | None, bool]:
    """(value, ok): the single value captured by ``rx``; ok=False when two different values appear."""
    values = {v.strip() for v in rx.findall(folded)}
    if len(values) > 1:
        return None, False
    return (values.pop() if values else None), True


def _filtered_call(folded: str) -> list[dict[str, Any]] | None:
    """One call that applies every filter value in the question.

    None: the question has no filter value (rank letter, department code, change type number,
    step number). []: it has one, but some filter or qualifier in it cannot be applied.
    """
    rank, ok_rank = _one(_RANK, folded)
    department, ok_department = _one(_DEPARTMENT, folded)
    change_type, ok_change_type = _one(_CHANGE_TYPE, folded)
    step, ok_step = _one(_STEP, folded)
    if not (ok_rank and ok_department and ok_change_type and ok_step):
        return []
    if rank is None and department is None and change_type is None and step is None:
        return None
    if _GROUP_PHRASE.search(folded) or _UNSUPPORTED.search(folded):
        return []
    for value, word in ((rank, _RANK_WORD), (department, _DEPARTMENT_WORD),
                        (change_type, _CHANGE_TYPE_WORD), (step, _STEP_WORD)):
        if value is None and word.search(folded):
            return []
    statuses = {code for code, rx in _STATUS if rx.search(folded)}
    if len(statuses) > 1:
        return []
    status = next(iter(statuses), "1")
    filters: dict[str, Any] = {}
    if rank is not None:
        filters["rank"] = rank.upper()
    if department is not None:
        filters["department"] = department.upper()
    if change_type is not None:
        filters["change_type"] = change_type
    if step is None:
        return [] if statuses else [_spec("list_reports", filters)]
    n = int(step)
    if not 1 <= n <= 30 or _STEP_NAME.search(folded):
        return []
    if not filters:
        return [_spec("list_reports_by_step", {"step_id": n, "status": status})]
    if status != "1":
        return []
    return [_spec("list_reports", {**filters, "waiting_step": f"{n:02d}"})]


def _not_done_step(folded: str) -> list[dict[str, Any]] | None:
    """D31: two list_reports_by_step calls (status 1 and 0) for "not done at step N"; None when no match."""
    match = _NOT_DONE_STEP.match(folded.rstrip(" ?.!"))
    if not match:
        return None
    n = int(match.group(1))
    if not 1 <= n <= 30:
        return []
    return [_spec("list_reports_by_step", {"step_id": n, "status": "1"}),
            _spec("list_reports_by_step", {"step_id": n, "status": "0"})]


def _step_where(folded: str) -> list[dict[str, Any]] | None:
    """B4: one count_reports call for "bước N đang chờ ở bộ phận nào"; None when no match."""
    match = _STEP_WHERE.match(folded.rstrip(" ?.!"))
    if not match:
        return None
    n = int(match.group(1))
    if not 1 <= n <= 30:
        return []
    return [_spec("count_reports", {"group_by": "department", "waiting_step": f"{n:02d}"})]


def _unapplied(folded: str) -> bool:
    """D14: the question carries a qualifier that no planned call would apply."""
    if any(rx.search(folded) for rx in _UNAPPLIED) or _NEGATED_STATUS.search(folded):
        return True
    return bool(_NEWEST.search(folded) and _NEWEST_SCOPE.search(folded))


def _status_without_step(folded: str) -> bool:
    """A status word with no step number and no "theo bước" group."""
    return bool(_STATUS_ANY.search(folded) and not _STEP.search(folded) and not _THEO_STEP.search(folded))


def _carried(scope: Mapping[str, str], group: str) -> dict[str, Any] | None:
    """S10 D28: the previous turn's scope as count_reports filters; None when it cannot be applied."""
    if scope.get("step_id"):
        return None
    out: dict[str, Any] = {key: scope[key] for key in ("department", "rank", "change_type", "waiting_step")
                           if scope.get(key)}
    for key in ("drbfm", "customer_report"):
        if scope.get(key):
            out[key] = scope[key] == "có"
    return None if group in out else out


def _group_filter(question: str, folded: str, scope: Mapping[str, str] | None = None) -> list[dict[str, Any]] | None:
    """S9: one count_reports call for a group question with filters.

    None: not a group question this rule decides. []: a group question with something the call
    cannot apply (doubt). Else one ``count_reports`` spec.
    """
    text = folded.rstrip(" ?.!")
    ask = _GROUP_ASK.match(text)
    by = None if ask else _GROUP_BY_PHRASE.match(text)
    match = ask or by
    if not match:
        return None
    group = _GROUP_FIELD[match.group("group")]
    rest = (match.group("pre") if by else "") + " " + match.group("rest")
    if _GROUP_REFUSE.search(rest):
        return []
    raw = unicodedata.normalize("NFC", question or "").lower()
    filters: dict[str, Any] = {}
    if _WAITING_RAW.search(raw) or _WAITING.search(rest) or _SLOW.search(rest):
        filters["waiting"] = True
        rest = _SLOW.sub(" ", _WAITING_WORDS.sub(" ", rest))
    for key, rx in (("rank", _RANK), ("department", _DEPARTMENT), ("change_type", _CHANGE_TYPE),
                    ("waiting_step", _STEP)):
        value, ok = _one(rx, rest)
        if not ok:
            return []
        if value is None:
            continue
        if key == group:
            return []
        if key == "waiting_step":
            if group == "waiting_step" or not 1 <= int(value) <= 30:
                return []
            value = f"{int(value):02d}"
            filters.pop("waiting", None)
        filters[key] = value.upper() if key in ("rank", "department") else value
        rest = rx.sub(" ", rest)
    if not set(rest.split()) <= _GROUP_FILLER:
        return [] if filters else None
    if not filters and by:
        return None
    if scope and ask and not set(filters) - {"waiting"}:
        carried = _carried(scope, group)
        if carried is None:
            return []
        filters.update(carried)
    if group == "waiting_step":
        filters["waiting"] = True
    if "waiting_step" in filters:
        filters.pop("waiting", None)
    return [_spec("count_reports", {"group_by": group, **filters})]


def names_own_scope(folded: str) -> bool:
    """D19: the question sets its own scope (a filter value, a reset word, or a qualifier the planner refuses)."""
    if any(rx.search(folded) for rx in (_RANK, _DEPARTMENT, _CHANGE_TYPE, _STEP, _SCOPE_RESET)):
        return True
    return _unapplied(folded) or _status_without_step(folded)


def applies_scope(question: str, scope: Mapping[str, str] | None, entities: list[str] | None = None) -> bool:
    """S10 D28: True when the planner routes this question with filters taken from ``scope``."""
    if not scope:
        return False
    routed = plan_tool_calls(question, list(entities or []), scope=scope)
    return bool(routed) and routed != plan_tool_calls(question, list(entities or []))


def _keyword(question: str) -> str | None:
    """None: no keyword request. "": a keyword request the planner must not route. Else the keyword."""
    raw = unicodedata.normalize("NFC", question or "").lower().rstrip()
    match = _KEYWORD.search(fold(_RAW_TAIL.sub("", raw)))
    if not match:
        return None
    keyword = (match.group(1) or match.group(2) or "").strip(_KW_STRIP)
    if _KW_REFUSE.search(keyword):
        return ""
    cut = _KW_CUT.search(keyword)
    if cut:
        if not set(keyword[cut.end():].strip(_KW_STRIP).split()) <= _KW_FILLER:
            return ""
        keyword = keyword[: cut.start()].strip(_KW_STRIP)
    return keyword if len(keyword) >= 2 else ""


def _summary_call(question: str, folded: str, entities: list[str]) -> list[dict[str, Any]] | None:
    """B1: the summarize_report spec for a narrow summary question.

    None: not a summary question. []: a summary question the planner must not route
    (ambiguous follow-up, filters the tool cannot apply, empty batch).
    """
    text = folded.rstrip(" ?.!")

    def _id_spec(rid: str) -> list[dict[str, Any]]:
        return [_spec("summarize_report", {"report_id": rid.upper()})]

    match = _SUMMARY_ID.match(text)
    if match:
        return _id_spec(match.group(1))
    found = report_id(question)
    if not found:
        manage = _MANAGE_CODE.search(folded)
        found = manage.group(0) if manage else None
    if (found and not _SUMMARY_REFUSE.search(folded)
            and (_SUMMARY_ABOUT_TAIL.search(text) or _SUMMARY_ABOUT_HEAD.match(text))):
        return _id_spec(found)
    if _PROGRESS.search(text) or _SUMMARY_FOLLOW.match(text):
        if found:
            return _id_spec(found)
        rid, ask = resolve_followup(question, entities)
        return [_spec("summarize_report", {"report_id": rid})] if rid else []
    match = _SUMMARY_BATCH.match(text)
    if match:
        n = int(match.group(1))
        if n < 1:
            return []
        mid = match.group("mid")
        rank, ok_rank = _one(_RANK, mid)
        department, ok_department = _one(_DEPARTMENT, mid)
        if not (ok_rank and ok_department):
            return []
        leftover = mid
        if rank:
            leftover = _RANK.sub(" ", leftover)
        if department:
            leftover = _DEPARTMENT.sub(" ", leftover)
        if not set(leftover.split()) <= _SUMMARY_FILLER:
            return []
        args: dict[str, Any] = {"limit": min(n, SUMMARY_LIMIT)}
        if rank:
            args["rank"] = rank.upper()
        if department:
            args["department"] = department.upper()
        return [_spec("summarize_report", args)]
    return None


COMPARE_LIMIT = 4
_COMPARE_WORD = re.compile(r"\bso sanh\b")
_COMPARE_ANY_ID = re.compile(r"\b(pcb_5m1e_\d{8}_\d{4}|[a-z]{2}-[a-z]\d{2}-\d{4}-\d{2})\b")
_COMPARE_BATCH = re.compile(
    r"^(?:hay |cho (?:toi|minh) )?so sanh (hai|ba|bon|\d{1,2}) bao cao (?P<mid>.*)$"
)
_WORD_NUM = {"hai": 2, "ba": 3, "bon": 4}
_COMPARE_FILLER = _SUMMARY_FILLER | {"moi", "nhat"}


def _compare_call(folded: str) -> list[dict[str, Any]] | None:
    """B2: narrow compare_reports routes; None if not a comparison question."""
    text = folded.rstrip(" ?.!")
    if not _COMPARE_WORD.search(text):
        return None
    ids = [m.upper() for m in _COMPARE_ANY_ID.findall(text)]
    if len(ids) >= 2:
        if "bao cao" not in text or len(ids) > COMPARE_LIMIT:
            return []
        return [_spec("compare_reports", {"report_ids": ", ".join(ids)})]
    if len(ids) == 1:
        return []
    match = _COMPARE_BATCH.match(text)
    if match:
        raw_n = match.group(1)
        n = _WORD_NUM.get(raw_n) if raw_n in _WORD_NUM else int(raw_n)
        if n < 2:
            return []
        mid = match.group("mid")
        if "moi nhat" not in mid:
            return []
        rank, ok_rank = _one(_RANK, mid)
        department, ok_department = _one(_DEPARTMENT, mid)
        if not (ok_rank and ok_department):
            return []
        leftover = mid.replace("moi nhat", " ")
        if rank:
            leftover = _RANK.sub(" ", leftover)
        if department:
            leftover = _DEPARTMENT.sub(" ", leftover)
        if not set(leftover.split()) <= _SUMMARY_FILLER:
            return []
        args: dict[str, Any] = {"limit": min(n, COMPARE_LIMIT)}
        if rank:
            args["rank"] = rank.upper()
        if department:
            args["department"] = department.upper()
        return [_spec("compare_reports", args)]
    if "bao cao" in text:
        return []
    return None


def plan_tool_calls(question: str, entities: list[str], *, broad: bool = False,
                    scope: Mapping[str, str] | None = None) -> list[dict[str, Any]]:
    """Tool calls the code runs before the LLM for a count/list/search question.

    Returns [] when the question names a report, is a follow-up, asks about capabilities,
    has a filter or qualifier the planned call would not apply, or matches no rule.
    ``broad=True`` adds two low-precision rules used only by the guard after a failed nudge.
    ``scope`` is the previous turn's filter scope; only the group rule reads it (D28).
    """
    folded = fold(question)
    # B2: compare questions (2-4 explicit ids or newest batch) before summary / id guard.
    compare = _compare_call(folded)
    if compare is not None:
        return compare
    # B1: summary questions (including ones with an explicit id) are decided before the
    # report-id guard, which would otherwise return [] for "tóm tắt báo cáo <id>".
    summary = _summary_call(question, folded, entities)
    if summary is not None:
        return summary
    # C12/C14 (design rev2): workflow and tab-count questions decide before the guards,
    # which would otherwise return [] first on "báo cáo" questions.
    guide = _guide_call(question, folded)
    if guide is not None:
        return guide
    tabs = _completed_tabs_call(folded)
    if tabs is not None:
        return tabs
    # Tier B routes, before the early guards for the same reason (design rev1/rev2):
    # field meaning and field-value searches need no catalog; the catalog tools do.
    web_read = _web_read_calls(question, folded)
    if web_read is not None:
        return web_read
    insight = _insight_calls(question, folded)
    if insight is not None:
        return insight
    if not folded or report_id(question) or _MANAGE_CODE.search(folded):
        return []
    if resolve_followup(question, entities) != (None, False):
        return []
    if _CAPABILITY.search(folded):
        return []
    not_done = _not_done_step(folded)
    if not_done is not None:
        return not_done
    step_where = _step_where(folded)
    if step_where is not None:
        return step_where
    filtered = _filtered_call(folded)
    if _unapplied(folded):
        return []
    # A3: a bare overview question routes to get_overview; with any filter value or filter word
    # (rank letter, department code, change type, step number) the filtered list routes win.
    if (_OVERVIEW.search(folded) and filtered is None
            and not any(rx.search(folded) for rx in (_GROUP_PHRASE, _RANK_WORD, _DEPARTMENT_WORD,
                                                     _CHANGE_TYPE_WORD, _STEP_WORD))):
        return [_spec("get_overview", {})]
    grouped = _group_filter(question, folded, scope)
    if grouped is not None:
        return grouped
    if _status_without_step(folded):
        return _broad(folded, filtered) if broad else []
    keyword = _keyword(question)
    if keyword is not None:
        if not keyword or filtered is not None:
            return []
        return [_spec("search_reports", {"keyword": keyword})]
    groups = [name for name, rx in _GROUPS if rx.search(folded)]
    if _COUNT.search(folded) and (_COUNT_SCOPE.search(folded) or set(groups) - {"rank"}):
        if filtered is not None:
            return filtered
        if groups:
            return [_spec("count_reports", {"group_by": g}) for g in groups[:MAX_COUNT_CALLS]]
        if _TOTAL.search(folded):
            return [_spec("count_reports", {"group_by": "rank"})]
    if _LIST.search(folded):
        if filtered is not None:
            return filtered
        if _NEWEST.search(folded):
            return [_spec("search_reports", {"keyword": ""})]
    return _broad(folded, filtered) if broad else []


def _broad(folded: str, filtered: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    """Low-precision rules (D7), used only by the guard after a failed nudge."""
    if filtered is not None:
        return []
    if _BROAD_LIST.search(folded):
        return [_spec("search_reports", {"keyword": ""})]
    if _BROAD_WAITING.search(folded):
        return [_spec("count_reports", {"group_by": "waiting_step"})]
    return []


def as_tool_calls(specs: list[dict[str, Any]], prefix: str) -> list[dict[str, Any]]:
    """OpenAI-style tool_calls for planned specs; ids are ``call_<prefix>_<i>_<tool>``."""
    return tool_calls(
        [CallSpec(spec["tool"], spec["args"]) for spec in specs],
        [f"call_{prefix}_{i}_{spec['tool']}" for i, spec in enumerate(specs)],
    )
