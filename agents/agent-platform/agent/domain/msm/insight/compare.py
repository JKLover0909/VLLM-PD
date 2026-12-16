"""Code-computed comparison tables for active machines."""
from __future__ import annotations

import datetime as dt
from collections import defaultdict

from .. import rules


def compare_groups(rows: list[dict], by: str = "department", name_of=None,
                   today: dt.date | None = None) -> list[dict]:
    if by not in ("department", "pic"):
        raise ValueError("by phải là department hoặc pic")
    today = today or rules.now().date()
    groups = defaultdict(lambda: {"total": 0, "overdue": 0, "expiringSoon": 0, "inProgress": 0})
    field = "departmentId" if by == "department" else "pic"
    for row in rows:
        if row.get("status") != "Active":
            continue
        codes = [part.strip() for part in str(row.get(field) or "").split(",") if part.strip()]
        labels = [name_of(code) if by == "pic" and name_of else code for code in codes] or ["(không có)"]
        status = rules.display_status(row, today)
        for label in labels:
            group = groups[label]
            group["total"] += 1
            if status == "Overdue":
                group["overdue"] += 1
            elif status == "Expiring soon":
                group["expiringSoon"] += 1
            elif status == "In progress":
                group["inProgress"] += 1
    out = [{"group": label, **counts,
            "overduePct": round(100 * counts["overdue"] / counts["total"], 1)}
           for label, counts in groups.items()]
    return sorted(out, key=lambda item: (-item["overdue"], -item["total"], item["group"]))
