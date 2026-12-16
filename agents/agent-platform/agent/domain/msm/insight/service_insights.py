"""Service insights (I1 weekly PIC load, I2 stuck) for the read-only service path.

No LLM, no chat module, no write path: everything reads through a client whose
session is the read-only wrapper. Counts, errors and coverage are honest — a gap
is never presented as an empty result.
"""
from __future__ import annotations

import datetime as dt
import threading

from .. import rules
from ..client import MsmApiError, MsmAuthError
from .digest import _pic_codes
from .stuck import stuck_items


class InsightAuthError(RuntimeError):
    """The service account is dead (bad sign-in, HTTP 401, sign-in cap) — fail the whole call."""


TOP_LEVEL_IDS = frozenset({"MSM_MACHINE_GET_001", "MSA_JUDGE_GET_001"})


def _is_auth(e: Exception) -> bool:
    if isinstance(e, MsmAuthError):
        return True
    return isinstance(e, MsmApiError) and (
        str(e).startswith("signin ") or "HTTP 401" in str(e))


class _Proxy:
    """Counting, error-classifying wrapper over a client that has get(api_id, params)."""

    def __init__(self, inner):
        self.inner = inner
        self.username = getattr(inner, "username", "")
        self.calls = 0
        self.errors = 0
        self.seen: dict[str, tuple[int, dict | None]] = {}
        self._cache: dict[str, list[dict]] = {}
        self._lock = threading.Lock()

    def rows(self, api_id: str, params: dict | None = None) -> list[dict]:
        params = params or None
        if params is None and api_id in self._cache:
            return self._cache[api_id]
        with self._lock:
            self.calls += 1
        try:
            r = self.inner.get(api_id, params)
        except Exception as e:  # noqa: BLE001 — every per-machine failure must be counted
            if _is_auth(e):
                raise InsightAuthError(str(e)) from e
            with self._lock:
                if api_id not in TOP_LEVEL_IDS:
                    self.errors += 1
            raise MsmApiError(str(e)) from e
        rows = r["rows"]
        with self._lock:
            if params is None:
                self.seen[api_id] = (len(rows), r.get("pagination"))
                self._cache[api_id] = rows
        return rows


class _ServiceTb:
    """Minimal service toolbox (FR-010): only what stuck_items needs."""

    def __init__(self, proxy: _Proxy):
        self.c = proxy
        self._users: list[dict] | None = None

    def users(self) -> list[dict]:
        if self._users is None:
            self._users = self.c.rows("SLM_USER_GET_001")
        return self._users

    def _name(self, uid: str | None) -> str | None:
        if not uid:
            return uid
        names = []
        for u in str(uid).split(","):
            hit = next((x for x in self.users()
                        if (x.get("userName") or "").lower() == u.strip().lower()), None)
            names.append(f"{u.strip()} ({hit.get('fullName')})" if hit else u.strip())
        return ", ".join(names)


def _coverage(proxy: _Proxy, per_machine_errors: int) -> tuple[dict, bool]:
    machines_seen, pagination = proxy.seen.get("MSM_MACHINE_GET_001", (0, None))
    pagination_total = (pagination or {}).get("totalRecords")
    partial = (pagination_total is None or machines_seen >= 999
               or pagination_total != machines_seen or per_machine_errors > 0)
    coverage = {"machines_seen": machines_seen,
                "pagination_total": pagination_total,
                "per_machine_errors": per_machine_errors}
    return coverage, partial


def _envelope(insight: str, now: dt.datetime, proxy: _Proxy, metrics: dict,
              cards: list[dict], per_machine_errors: int) -> dict:
    coverage, partial = _coverage(proxy, per_machine_errors)
    return {
        "insight": insight,
        "computed_at": now.isoformat(),
        "scope": "all",
        "partial": partial,
        "coverage": coverage,
        "metrics": metrics,
        "source_calls": proxy.calls,
        "baseline": None,
        "stale": False,
        "cards": cards,
    }


def run_stuck(client, *, now: dt.datetime | None = None, scope: str = "all") -> dict:
    if scope != "all":
        raise ValueError("scope phải là 'all'")
    now = now or rules.now()
    proxy = _Proxy(client)
    tb = _ServiceTb(proxy)
    machines = proxy.rows("MSM_MACHINE_GET_001")
    pic_by_machine = {m.get("machineId"): m.get("pic") for m in machines if m.get("machineId")}
    items = stuck_items(tb, today=now.date())

    cards = []
    for item in items:
        mid = item.get("machineId")
        rule = item["rule"]
        step = item.get("next_step")
        card_id = f"stuck:{mid}:{rule}" if rule != "R4" else f"stuck:{mid}:R4:{step}"
        entities = {"machine_id": mid}
        raw_pic = pic_by_machine.get(mid)
        if raw_pic:
            entities["pic"] = raw_pic
        cards.append({
            "id": card_id,
            "kind": "stuck_item",
            "severity": "warn",
            "title": f"{item.get('machineName') or mid} kẹt: {item['reason']}",
            "detail": (f"Trễ {item.get('days_late', 0)} ngày. PIC: {item.get('pic') or 'chưa có'}. "
                       f"Bước tiếp theo: {step}"),
            "entities": entities,
            "ask": f"Vì sao máy {mid} bị kẹt và ai cần xử lý?",
        })

    return _envelope("stuck", now, proxy, {"stuck": len(items)}, cards, proxy.errors)


def _days_left(m: dict, today: dt.date) -> int | None:
    nc = m.get("nextCalibration")
    if not nc:
        return None
    due = dt.datetime.fromtimestamp(int(float(nc)), rules.TZ).date()
    return (due - today).days


def run_pic_load(client, *, now: dt.datetime | None = None, scope: str = "all") -> dict:
    if scope != "all":
        raise ValueError("scope phải là 'all'")
    now = now or rules.now()
    today = now.date()
    proxy = _Proxy(client)
    tb = _ServiceTb(proxy)
    machines = proxy.rows("MSM_MACHINE_GET_001")

    due_ids: set[str] = set()
    overdue_ids: set[str] = set()
    no_due_date = 0
    groups: dict[str, dict[str, set[str]]] = {}
    no_pic = {"due": set(), "overdue": set()}

    for m in machines:
        if m.get("status") != "Active":
            continue
        mid = m.get("machineId")
        days = _days_left(m, today)
        if days is None:
            no_due_date += 1
        due = days is not None and 0 <= days <= 7
        overdue = rules.display_status(m, today) == "Overdue"
        if due:
            due_ids.add(mid)
        if overdue:
            overdue_ids.add(mid)
        if not (due or overdue):
            continue
        codes = _pic_codes(m.get("pic"))
        for code in codes or [None]:
            bucket = no_pic if code is None else groups.setdefault(
                code, {"due": set(), "overdue": set()})
            if due:
                bucket["due"].add(mid)
            if overdue:
                bucket["overdue"].add(mid)

    start = today.isoformat()
    end = (today + dt.timedelta(days=7)).isoformat()
    cards = []
    for code, bucket in groups.items():
        n_due, n_over = len(bucket["due"]), len(bucket["overdue"])
        if n_due + n_over == 0:
            continue
        name = tb._name(code)
        cards.append({
            "id": f"pic_load:{code}:{start}",
            "kind": "pic_load",
            "severity": "warn" if n_over else "info",
            "title": (f"{name} có {n_due} máy đến hạn trong 7 ngày" if n_due
                      else f"{name} có {n_over} máy quá hạn hiệu chuẩn"),
            "detail": f"Đã quá hạn: {n_over} máy. Cửa sổ: {start} đến {end}.",
            "entities": {"pic": code},
            "ask": f"Những máy nào của {name} đến hạn hiệu chuẩn trong 7 ngày tới?",
        })
    cards.sort(key=lambda c: (-len(groups[c["entities"]["pic"]]["overdue"]),
                              -len(groups[c["entities"]["pic"]]["due"]),
                              c["entities"]["pic"]))
    n_due, n_over = len(no_pic["due"]), len(no_pic["overdue"])
    if n_due + n_over > 0:
        cards.append({
            "id": f"pic_load:none:{start}",
            "kind": "pic_load",
            "severity": "warn" if n_over else "info",
            "title": (f"{n_due} máy đến hạn trong 7 ngày chưa có người phụ trách"
                      if n_due else f"{n_over} máy quá hạn hiệu chuẩn chưa có người phụ trách"),
            "detail": f"Đã quá hạn: {n_over} máy. Cửa sổ: {start} đến {end}.",
            "entities": {"no_pic": True},
            "ask": ("Những máy nào đến hạn hiệu chuẩn trong 7 ngày tới mà "
                    "chưa có người phụ trách?"),
        })

    metrics = {
        "machines_due": len(due_ids),
        "machines_overdue": len(overdue_ids),
        "pics": sum(1 for b in groups.values() if b["due"] or b["overdue"]),
        "machines_without_pic": len(no_pic["due"] | no_pic["overdue"]),
        "no_due_date": no_due_date,
    }
    return _envelope("pic_load", now, proxy, metrics, cards, 0)


def baseline_check(machines: int, previous: int | None, *, minimum: int,
                   max_drop: float) -> dict:
    if machines < minimum:
        reason = "below_minimum"
    elif previous and (previous - machines) / previous > max_drop:
        reason = "drop"
    else:
        reason = None
    return {"ok": reason is None, "machines": machines, "previous": previous,
            "reason": reason}


def status_rows(client, *, now: dt.datetime | None = None) -> dict:
    now = now or rules.now()
    today = now.date()
    proxy = _Proxy(client)
    machines = proxy.rows("MSM_MACHINE_GET_001")
    counts: dict[str, int] = {}
    for m in machines:
        if m.get("status") != "Active":
            continue
        value = rules.display_status(m, today)
        counts[value] = counts.get(value, 0) + 1

    computed_at = now.isoformat()
    rows = [{"id": "overview:total", "label": "Tổng số thiết bị", "value": len(machines),
             "scope": "all", "computed_at": computed_at}]
    for value in sorted(counts):
        rows.append({
            "id": f"overview:status:{value.replace(' ', '-').lower()}",
            "label": f"Đang hoạt động: {value}",
            "value": counts[value],
            "scope": "all",
            "computed_at": computed_at,
        })
    coverage, partial = _coverage(proxy, 0)
    return {"computed_at": computed_at, "scope": "all", "partial": partial,
            "coverage": coverage, "source_calls": proxy.calls, "rows": rows}
