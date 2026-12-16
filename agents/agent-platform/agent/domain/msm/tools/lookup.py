"""Danh mục bộ phận / người và khớp mờ (002 luồng A).

Bộ phận lấy từ cột `departmentId` của danh sách máy (giá trị là tên công đoạn,
có thể nhiều tên nối bằng dấu phẩy — đã kiểm trên MSM_MACHINE_GET_001);
khớp mờ bỏ dấu, không phân biệt hoa thường, dùng cho tên người dùng nói gần đúng.
"""
from __future__ import annotations

import difflib
import unicodedata

from .. import rules
from .registry import tool

DEPT_CACHE_TTL_S = 600                                # cache 10 phút
FUZZY_THRESHOLD = 0.6                                 # điểm difflib tối thiểu để tính là khớp


def _fold(s) -> str:
    """Bỏ dấu + chữ thường: 'Laser Drilling', 'Hải' → so khớp được tên gần đúng."""
    return "".join(c for c in unicodedata.normalize("NFD", str(s or "").casefold())
                   if unicodedata.category(c) != "Mn").strip()


class Department(str):
    """Đại diện cho một bộ phận/công đoạn: kế thừa str để giữ tương thích (s.casefold(), s in set, ...)
    đồng thời hỗ trợ truy cập dict d['departmentId'], d['departmentName'].
    """
    def __new__(cls, data: dict):
        did = str(data.get("departmentId") or "")
        instance = super().__new__(cls, did)
        instance._data = {
            "departmentId": did,
            "departmentName": str(data.get("departmentName") or did),
        }
        return instance

    @property
    def departmentId(self) -> str:
        return self._data["departmentId"]

    @property
    def departmentName(self) -> str:
        return self._data["departmentName"]

    def __getitem__(self, key):
        return self._data[key]

    def get(self, key, default=None):
        return self._data.get(key, default)

    def __contains__(self, key):
        if key in self._data:
            return True
        return super().__contains__(key)

    def __eq__(self, other):
        if isinstance(other, str):
            return str(self) == other or self._data.get("departmentName") == other
        if isinstance(other, dict):
            return self._data == other
        return super().__eq__(other)

    def __hash__(self):
        return hash(str(self))


def departments(tb) -> list[Department]:
    """Danh mục bộ phận/công đoạn từ MSM_PROCESS_PHYSICAL_GET và MSM_MACHINE_DEPARTMENT_GET,
    kèm fallback từ MSM_MACHINE_GET_001. Cache 10 phút.
    """
    cached = getattr(tb, "_depts", None)
    if cached and cached[0] == id(tb.c) and (rules.now() - cached[1]).total_seconds() < DEPT_CACHE_TTL_S:
        return list(cached[2])
    depts: dict[str, Department] = {}
    # 1. MSM_PROCESS_PHYSICAL_GET
    for r in tb.c.rows("MSM_PROCESS_PHYSICAL_GET"):
        pid = str(r.get("processId") or "").strip()
        pname = str(r.get("processName") or pid).strip()
        if pid:
            depts.setdefault(pid.casefold(), Department({"departmentId": pid, "departmentName": pname}))
    # 2. MSM_MACHINE_DEPARTMENT_GET
    for r in tb.c.rows("MSM_MACHINE_DEPARTMENT_GET"):
        did = str(r.get("departmentId") or "").strip()
        dname = str(r.get("departmentName") or did).strip()
        if did:
            depts.setdefault(did.casefold(), Department({"departmentId": did, "departmentName": dname}))
    # 3. Fallback MSM_MACHINE_GET_001 nếu master rỗng
    if not depts:
        for r in tb.c.rows("MSM_MACHINE_GET_001"):
            for part in str(r.get("departmentId") or "").split(","):
                name = part.strip()
                if name:
                    depts.setdefault(name.casefold(), Department({"departmentId": name, "departmentName": name}))
    out = sorted(depts.values(), key=lambda d: d["departmentId"])
    tb._depts = (id(tb.c), rules.now(), out)
    return list(out)


def resolve_department(tb, text: str) -> str | None:
    """Tách dấu phẩy, kiểm tra từng token khớp departmentId hoặc departmentName (không phân biệt hoa thường).
    Nếu tất cả khớp -> trả chuỗi ID chuẩn nối bằng dấu phẩy (vd: 'LASER DRILLING,PD').
    Nếu có bất kỳ token nào sai -> trả None.
    """
    if not text or not str(text).strip():
        return None
    depts = departments(tb)
    tokens = [t.strip() for t in str(text).split(",") if t.strip()]
    if not tokens:
        return None
    canonical_ids = []
    for tok in tokens:
        tok_fold = _fold(tok)
        matched = None
        for d in depts:
            if _fold(d["departmentId"]) == tok_fold or _fold(d["departmentName"]) == tok_fold:
                matched = d["departmentId"]
                break
        if not matched:
            return None
        canonical_ids.append(matched)
    return ",".join(canonical_ids)


def normalize_pic(tb, text: str) -> str | None:
    """Bỏ hậu tố (vd: ' (...)', ' — ...', ' - ...').
    So khớp username hoặc họ tên với danh sách người dùng trong tb.users().
    Trả về userName chuẩn nếu khớp, ngược lại None.
    """
    if not text or not str(text).strip():
        return None
    raw = str(text).strip()
    import re
    cleaned = re.sub(r"\s*(\(.*?\)|[—–-].*)$", "", raw).strip()
    c_fold = _fold(cleaned)
    raw_fold = _fold(raw)
    users = tb.users()
    for u in users:
        uname = str(u.get("userName") or "").strip()
        fname = str(u.get("fullName") or "").strip()
        if _fold(uname) in (c_fold, raw_fold) or _fold(fname) in (c_fold, raw_fold):
            return uname
    return None


def match_department(q: str, names: list[str]) -> list[str]:
    """Bộ phận khớp gần đúng: chứa / chứa-ngược / điểm difflib; trả tên (gốc) sắp theo điểm."""
    fq = _fold(q)
    if not fq:
        return []
    exact = [n for n in names if _fold(n) == fq]
    if exact:                                  # tên đúng → chỉ tên đó (đo 05/11: "LASER DRILLING" kéo cả XRAY DRILLING)
        return exact
    scored: list[tuple[float, str]] = []
    for n in names:
        fn = _fold(n)
        if not fn:
            continue
        if fq in fn or fn in fq:
            scored.append((1.0, n))
        else:
            ratio = difflib.SequenceMatcher(None, fq, fn).ratio()
            if ratio >= FUZZY_THRESHOLD:
                scored.append((ratio, n))
    return [n for _, n in sorted(scored, key=lambda x: (-x[0], x[1]))]


def _match_person_once(q: str, users: list[dict]) -> list[dict]:
    fq = _fold(q)
    if not fq:
        return []
    exact = [u for u in users if fq in {_fold(u.get("userName")), _fold(u.get("fullName"))}]
    if exact:
        return exact
    scored: list[tuple[float, str, dict]] = []
    for u in users:
        ratio = max((difflib.SequenceMatcher(None, fq, _fold(u.get(k) or "")).ratio()
                     for k in ("userName", "fullName")), default=0.0)
        hay = _fold(" ".join(filter(None, [u.get("userName"), u.get("fullName")])))
        if fq in hay:
            ratio = 1.0
        if ratio >= FUZZY_THRESHOLD:
            scored.append((ratio, str(u.get("userName") or ""), u))
    scored.sort(key=lambda x: (-x[0], x[1]))
    return [u for _, _, u in scored]


def match_person(q: str, users: list[dict]) -> list[dict]:
    """Người khớp theo mã hoặc họ tên (không phân biệt hoa thường / dấu).

    Lượt 1 khớp nguyên câu để giữ tên thật kết thúc bằng hư từ ("Nguyễn Văn Thôi");
    lượt 2 mới bỏ từ đệm cuối câu rồi khớp lại khi lượt 1 không có kết quả.
    """
    hits = _match_person_once(q, users)
    if hits:
        return hits
    from .resolution import strip_conversational_fillers
    stripped = strip_conversational_fillers(q)
    if stripped and stripped != q:
        return _match_person_once(stripped, users)
    return []


def nearest_names(q: str, names: list[str], k: int = 3) -> list[str]:
    """≤ k tên bộ phận gần nhất theo difflib — dùng khi khớp mờ trả 0."""
    fq = _fold(q)
    scored = sorted(((difflib.SequenceMatcher(None, fq, _fold(n)).ratio(), n) for n in names),
                    key=lambda x: (-x[0], x[1]))
    return [n for _, n in scored[:k]]


def nearest_people(q: str, users: list[dict], k: int = 3) -> list[str]:
    """≤ k người gần nhất (định dạng 'mã (họ tên)') — dùng khi khớp mờ trả 0."""
    fq = _fold(q)
    scored = sorted(((max((difflib.SequenceMatcher(None, fq, _fold(u.get(k2) or "")).ratio()
                           for k2 in ("userName", "fullName")), default=0.0),
                      str(u.get("userName") or ""), u) for u in users),
                    key=lambda x: (-x[0], x[1]))
    return [f'{u.get("userName")} ({u.get("fullName")})' for _, _, u in scored[:k]]


@tool("list_departments", "Danh sách bộ phận (departmentId) đang có trong danh sách máy — "
      "dùng để lọc search_machines theo department, hoặc kiểm tra tên bộ phận người dùng vừa nói.")
def list_departments(tb):
    names = departments(tb)
    return {"count": len(names), "departments": names}
