"""Read-only HTTP client for the 5M1E backend (5m1eRegischanging table)."""
from __future__ import annotations

import json
import threading
import time
from typing import Any, Callable

import requests

from . import config

TABLE_PATH = "/api/new5m1e/5m1eRegischanging/get5m1eTable"
SELECT_PATH = "/api/new5m1e/5m1eRegischanging/manageSelectByElement"
# C11/C13 (design rev 2): read-only web endpoints behind a strict action/form allow-list.
# COR_CP_00_EDIT is read only through _profile_dynamics (C15) with its own allow-list; the
# tool path below never exposes it, and its rows carry sensitive fields that are never kept.
DYNAMICS_PATH = "/api/dynamics"
HTML_FORM_PATH = "/core/htmlForm"
I18N_PATH = "/languagelogin"
READ_ACTIONS = frozenset({"SEARCH_BAR_FIND_OPTION"})
FORM_IDS = frozenset({"QMS_5M1E"})
SEARCH_ID = "QMS_5M1E_SEARCH_001_MKHC"
# C15: the web reads the signed-in user's profile with one fixed dynamics call
# (frontend tabs_bar.js getUser(): ServiceName = schemaCoreLowerCase, Condition User_Name).
PROFILE_ACTION = "COR_CP_00_EDIT"
PROFILE_ACTIONS = frozenset({PROFILE_ACTION})
PROFILE_SERVICE = "mes_core_mkhc"
CORE_SCHEMA = "MES_CORE_MKHC"


class Fivem1eApiError(RuntimeError):
    pass


class Fivem1eAuthError(Fivem1eApiError):
    """The 5M1E JWT is invalid or expired."""


class Fivem1eClient:
    """Fetches every report the signed-in user may see, in pages.

    The API accepts a raw SQL fragment in ``Where``. The client always sends
    ``"1=1"`` so model output can never reach that field; filtering happens in
    :mod:`domain.fivem1e.reports`.
    """

    def __init__(
        self,
        username: str | None = None,
        password: str | None = None,
        api_url: str | None = None,
        session: Any | None = None,
        page_size: int | None = None,
        max_pages: int | None = None,
        cache_ttl_s: float | None = None,
        clock: Callable[[], float] | None = None,
        token: str | None = None,
    ):
        self.username = username or ""
        self.password = password
        self.api_url = (api_url or config.API_URL).rstrip("/")
        self.s = session or requests.Session()
        self.page_size = max(1, int(page_size or config.PAGE_SIZE))
        self.max_pages = max(1, int(max_pages or config.MAX_PAGES))
        self.cache_ttl_s = float(
            cache_ttl_s if cache_ttl_s is not None else config.CACHE_TTL_S
        )
        self.clock = clock or time.monotonic
        self.token: str | None = token
        if token:
            self.s.headers["Authorization"] = f"Bearer {token}"
        self.truncated = False
        # C15: display name + division of the signed-in user; never email/phone/ids/levels.
        self.profile: dict[str, str] | None = None
        self._cache: tuple[list[dict], bool] | None = None
        self._cache_at = 0.0
        self._select_cache: dict[str, dict[str, str]] | None = None
        self._search_options: list[dict] | None = None
        self._form_meta: dict[str, list[dict]] = {}
        self._i18n: dict[str, str] | None = None
        self._lock = threading.RLock()

    def __repr__(self) -> str:  # never password, token or profile (C15)
        return f"Fivem1eClient(username={self.username!r}, authed={bool(self.token)})"

    @classmethod
    def from_token(cls, token: str, username: str = "", **kwargs: Any) -> "Fivem1eClient":
        import base64
        import json
        sub = username
        if not sub and "." in token:
            try:
                parts = token.split(".")
                if len(parts) >= 2:
                    payload = parts[1]
                    payload += "=" * (-len(payload) % 4)
                    sub = json.loads(base64.urlsafe_b64decode(payload)).get("sub", "")
            except Exception:
                pass
        return cls(username=sub or "viewer", password=None, token=token, **kwargs)

    def verify(self) -> None:
        self._ensure()
        try:
            r = self._post_page(0)
            if hasattr(r, "status_code") and r.status_code == 401:
                raise Fivem1eAuthError("Token 5M1E hết hạn hoặc không hợp lệ")
        except Fivem1eAuthError:
            raise
        except Exception:
            pass

    def signin(self) -> str:
        if not self.password:
            raise Fivem1eAuthError("Thiếu mật khẩu 5M1E để đăng nhập")
        url = f"{self.api_url}/user/signin"
        r = self.s.post(
            url,
            json={"username": self.username, "password": self.password},
            timeout=15,
        )
        if r.status_code >= 400:
            raise Fivem1eAuthError(f"Đăng nhập 5M1E thất bại (HTTP {r.status_code})")
        try:
            body = r.json()
        except Exception as exc:
            raise Fivem1eApiError("Phản hồi đăng nhập 5M1E không phải JSON") from exc
        if body.get("code") != 200:
            raise Fivem1eAuthError(f"Đăng nhập 5M1E thất bại: {body.get('message')}")
        data = body.get("data") or {}
        token = data.get("token") if isinstance(data, dict) else None
        token = token or body.get("token")
        if not token:
            raise Fivem1eAuthError("Phản hồi đăng nhập 5M1E không có token")
        self.token = token
        self.s.headers["Authorization"] = f"Bearer {token}"
        # C15: keep only the display name and division of the user block (E2); the same block
        # carries email/phone/ids that are never stored.
        user = data.get("user") if isinstance(data, dict) else None
        self.profile = _profile_dict(
            _pick(user, ("fullname",)), _pick(user, ("divisionname",)),
        )
        self._cache = None
        # The password is used once for sign-in; only the JWT stays for the session.
        self.password = None
        return token

    def _ensure(self) -> None:
        if not self.token:
            self.signin()

    def _post_page(self, offset: int) -> Any:
        body = {
            "Offset": offset,
            "Limit": self.page_size,
            "Order": "Id",
            "Direction": "ASC",
            "Where": "1=1",
            "Action_Name": "main",
            "Is_HQ": False,
            "filterByObject": None,
        }
        return self.s.post(
            f"{self.api_url}{TABLE_PATH}",
            json=body,
            timeout=30,
        )

    @staticmethod
    def _payload(response: Any) -> dict:
        try:
            payload = response.json()
        except Exception as exc:
            raise Fivem1eApiError("Phản hồi 5M1E không phải JSON") from exc
        if not isinstance(payload, dict):
            raise Fivem1eApiError("Phản hồi 5M1E không đúng định dạng")
        code = payload.get("code")
        if code not in (None, 200):
            raise Fivem1eApiError(f"5M1E báo lỗi: {payload.get('message')}")
        return payload

    def load_reports(self, force: bool = False) -> tuple[list[dict], bool]:
        """Return ``(rows, truncated)`` for every report the user may see."""
        with self._lock:
            now = self.clock()
            if (
                not force
                and self._cache is not None
                and now - self._cache_at < self.cache_ttl_s
            ):
                return [dict(row) for row in self._cache[0]], self._cache[1]

            self._ensure()
            rows: list[dict] = []
            seen: set[str] = set()
            truncated = False
            offset = 0
            pages = 0

            while True:
                response = self._post_page(offset)
                if response.status_code == 401:
                    raise Fivem1eAuthError(
                        "Phiên đăng nhập 5M1E đã hết hạn; vui lòng đăng nhập lại"
                    )
                if response.status_code != 200:
                    text = getattr(response, "text", "")
                    raise Fivem1eApiError(
                        f"5M1E HTTP {response.status_code}: {str(text)[:200]}"
                    )

                page = self._payload(response).get("data") or []
                if not isinstance(page, list):
                    raise Fivem1eApiError("Danh sách báo cáo 5M1E không đúng định dạng")

                for row in page:
                    if not isinstance(row, dict):
                        continue
                    rid = str(row.get("Report_Id") or "")
                    if rid and rid in seen:
                        continue
                    if rid:
                        seen.add(rid)
                    rows.append(row)

                pages += 1
                if len(page) < self.page_size:
                    break
                if pages >= self.max_pages:
                    truncated = True
                    break
                offset += self.page_size

            self._cache = (rows, truncated)
            self._cache_at = now
            self.truncated = truncated
            return [dict(row) for row in rows], truncated

    def select_catalog(self, force: bool = False) -> dict[str, dict[str, str]]:
        """``GET manageSelectByElement`` (C10): ``{select_key: {value: label}}``, cached.

        Read-only; the frontend loads the same map at boot (``reg.js:583``). Used by the
        fields contract test, never by the model directly.
        """
        with self._lock:
            if self._select_cache is None or force:
                self._ensure()
                r = self.s.get(f"{self.api_url}{SELECT_PATH}", timeout=15)
                if r.status_code == 401:
                    raise Fivem1eAuthError(
                        "Phiên đăng nhập 5M1E đã hết hạn; vui lòng đăng nhập lại"
                    )
                if r.status_code != 200:
                    raise Fivem1eApiError(
                        f"5M1E HTTP {r.status_code}: {str(getattr(r, 'text', ''))[:200]}"
                    )
                self._select_cache = parse_select_catalog(self._payload(r))
            return dict(self._select_cache)


    def _dynamics(self, action: str, condition: dict) -> dict:
        """POST /api/dynamics for one allow-listed read action; anything else is refused."""
        if action not in READ_ACTIONS:
            raise Fivem1eApiError(f"Action /api/dynamics không được phép: {action}")
        self._ensure()
        r = self.s.post(
            f"{self.api_url}{DYNAMICS_PATH}",
            json={"ServiceName": "mes_core", "ActionName": action, "Condition": condition},
            timeout=15,
        )
        if r.status_code == 401:
            raise Fivem1eAuthError("Phiên đăng nhập 5M1E đã hết hạn; vui lòng đăng nhập lại")
        if r.status_code != 200:
            raise Fivem1eApiError(
                f"5M1E HTTP {r.status_code}: {str(getattr(r, 'text', ''))[:200]}"
            )
        return self._payload(r)

    def search_options(self) -> list[dict]:
        """C11: the 9 search-bar fields from ``SEARCH_BAR_FIND_OPTION``, cached for the client
        lifetime. Parses the ``Option_Value`` JSON; field names/labels only, never the raw SQL
        some options carry (design R6)."""
        with self._lock:
            if self._search_options is None:
                body = self._dynamics("SEARCH_BAR_FIND_OPTION", {
                    "SearchId": SEARCH_ID,
                    "SchemaName": "mes_core",
                })
                self._search_options = parse_search_options(body)
            return [dict(row) for row in self._search_options]

    def form_meta(self, form_id: str = "QMS_5M1E") -> list[dict]:
        """C13: ``POST /core/htmlForm?Form_Id=`` for the one allowed form, cached per form."""
        if form_id not in FORM_IDS:
            raise Fivem1eApiError(f"Form không được phép: {form_id}")
        with self._lock:
            if form_id not in self._form_meta:
                self._ensure()
                r = self.s.post(
                    f"{self.api_url}{HTML_FORM_PATH}?Form_Id={form_id}",
                    json={},
                    timeout=15,
                )
                if r.status_code == 401:
                    raise Fivem1eAuthError(
                        "Phiên đăng nhập 5M1E đã hết hạn; vui lòng đăng nhập lại"
                    )
                if r.status_code != 200:
                    raise Fivem1eApiError(
                        f"5M1E HTTP {r.status_code}: {str(getattr(r, 'text', ''))[:200]}"
                    )
                self._form_meta[form_id] = parse_form_meta(self._payload(r))
            return [dict(row) for row in self._form_meta[form_id]]

    def i18n(self) -> dict[str, str]:
        """C16: ``/languagelogin`` Vi column only, cached; ``{key: vi}``."""
        with self._lock:
            if self._i18n is None:
                self._ensure()
                r = self.s.get(f"{self.api_url}{I18N_PATH}", timeout=15)
                if r.status_code == 401:
                    raise Fivem1eAuthError(
                        "Phiên đăng nhập 5M1E đã hết hạn; vui lòng đăng nhập lại"
                    )
                if r.status_code != 200:
                    raise Fivem1eApiError(
                        f"5M1E HTTP {r.status_code}: {str(getattr(r, 'text', ''))[:200]}"
                    )
                self._i18n = parse_i18n(self._payload(r))
            return dict(self._i18n)

    def fetch_profile(self, force: bool = False) -> dict[str, str] | None:
        """C15 (JWT path): lazily read the signed-in user's profile, cached per client.

        One fixed dynamics read keyed by the existing username (frontend ``tabs_bar.js
        getUser()``); only ``Full_Name`` and ``Division_Id`` are kept — the same rows carry
        email/User_Level/credential fields that are never stored. One extra read per session
        (design Q5): failures and missing rows are cached as an empty profile, so the caller
        treats the division as soft context that never blocks an answer.
        """
        with self._lock:
            if self.profile is not None and not force:
                return dict(self.profile) if self.profile else None
            if not self.username:
                return None
            try:
                body = self._profile_dynamics(PROFILE_ACTION, {
                    "User_Name": self.username,
                    "schemaCore": CORE_SCHEMA,
                })
                rows = body.get("data") or []
                first = rows[0] if isinstance(rows, list) and rows and isinstance(rows[0], dict) else {}
                self.profile = _profile_dict(
                    _pick(first, ("full_name",)), _pick(first, ("division_id",)),
                ) or {}
            except (Fivem1eApiError, requests.RequestException):
                self.profile = {}
            return dict(self.profile) if self.profile else None

    def _profile_dynamics(self, action: str, condition: dict) -> dict:
        """POST /api/dynamics for the one allow-listed profile read; the tool path never sees it."""
        if action not in PROFILE_ACTIONS:
            raise Fivem1eApiError(f"Action /api/dynamics không được phép: {action}")
        self._ensure()
        r = self.s.post(
            f"{self.api_url}{DYNAMICS_PATH}",
            json={"ServiceName": PROFILE_SERVICE, "ActionName": action, "Condition": condition},
            timeout=15,
        )
        if r.status_code == 401:
            raise Fivem1eAuthError("Phiên đăng nhập 5M1E đã hết hạn; vui lòng đăng nhập lại")
        if r.status_code != 200:
            raise Fivem1eApiError(
                f"5M1E HTTP {r.status_code}: {str(getattr(r, 'text', ''))[:200]}"
            )
        return self._payload(r)


def _pick(row: Any, names: tuple[str, ...]) -> Any:
    """First present key (lower-cased) among ``names`` from a mapping row; else None."""
    if not isinstance(row, dict):
        return None
    keys = {str(k).lower(): v for k, v in row.items()}
    for name in names:
        value = keys.get(name)
        if value not in (None, ""):
            return value
    return None


def _profile_dict(full_name: Any, division: Any) -> dict[str, str] | None:
    """``{"fullName", "divisionName"}`` from the two allow-listed values; None when both empty."""
    profile: dict[str, str] = {}
    if full_name:
        profile["fullName"] = str(full_name)
    if division:
        profile["divisionName"] = str(division)
    return profile or None


def parse_search_options(payload: Any) -> list[dict]:
    """``[{field, label, type}]`` from a dynamics body: ``data[].Option_Value`` JSON strings."""
    data = payload.get("data") if isinstance(payload, dict) else None
    out: list[dict] = []
    for item in data or []:
        raw = item.get("Option_Value") if isinstance(item, dict) else None
        if isinstance(raw, str):
            try:
                parsed = json.loads(raw)
            except Exception:
                continue
        else:
            parsed = raw
        entries = parsed if isinstance(parsed, list) else [parsed] if isinstance(parsed, dict) else []
        for entry in entries:
            field = _pick(entry, ("field", "fieldname", "name"))
            if not field:
                continue
            out.append({
                "field": str(field),
                "label": str(_pick(entry, ("label", "title")) or ""),
                "type": str(_pick(entry, ("type", "control_type", "controltype", "datatype")) or ""),
            })
    return out


def parse_form_meta(payload: Any) -> list[dict]:
    """``[{field, label, type, options}]`` from a /core/htmlForm body."""
    data = payload.get("data") if isinstance(payload, dict) else None
    if isinstance(data, dict):
        for key in ("fields", "rows", "items", "data"):
            if isinstance(data.get(key), list):
                data = data[key]
                break
    rows = data if isinstance(data, list) else []
    out: list[dict] = []
    for row in rows:
        field = _pick(row, ("field", "fieldname", "field_name", "name", "element", "element_id"))
        if not field:
            continue
        options = _pick(row, ("options", "select_options", "items"))
        out.append({
            "field": str(field),
            "label": str(_pick(row, ("label", "label_vn", "title", "text", "desc", "description")) or ""),
            "type": str(_pick(row, ("type", "control_type", "controltype", "input_type", "datatype")) or ""),
            "options": options if isinstance(options, (list, dict)) else [],
        })
    return out


def parse_i18n(payload: Any) -> dict[str, str]:
    """``{key: vi}`` from a /languagelogin body (Vi column only, C16)."""
    data = payload.get("data") if isinstance(payload, dict) else None
    rows = data if isinstance(data, list) else []
    out: dict[str, str] = {}
    for row in rows:
        key = _pick(row, ("key", "name", "code", "id"))
        vi = _pick(row, ("vi", "vn"))
        if key:
            out[str(key)] = str(vi or "")
    return out


def parse_select_catalog(payload: Any) -> dict[str, dict[str, str]]:
    """Extract ``SELECT`` from a manageSelectByElement body (top level or under ``data``)."""
    select: Any = None
    if isinstance(payload, dict):
        select = payload.get("SELECT")
        if select is None and isinstance(payload.get("data"), dict):
            select = payload["data"].get("SELECT")
    return {
        str(key): {str(value): str(label) for value, label in (options or {}).items()}
        for key, options in (select or {}).items()
    }
