#!/usr/bin/env python3
"""Add missing employees to the directory without dropping the table.

Input is a JSON list of {"employee_id", "full_name", "department"}. The default
is a dry run; --apply backs up the database first and inserts only rows whose ID
is absent. Existing IDs with a different name/department or colliding emails are
reported and never overwritten.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.import_employee_directory import build_company_email  # noqa: E402


def plan(connection: sqlite3.Connection, rows: list[dict]) -> dict:
    existing = {
        r[0]: r for r in connection.execute(
            "SELECT employee_id, full_name, department, company_email FROM employees"
        )
    }
    emails = {
        (r[3] or "").casefold(): r[0] for r in existing.values() if r[3]
    }
    result = {"insert": [], "same": [], "conflict": []}
    seen_ids: set[str] = set()
    for row in rows:
        eid = str(row["employee_id"]).strip()
        name = " ".join(str(row["full_name"]).split())
        dept = str(row["department"]).strip()
        email = build_company_email(eid, name)
        if eid in seen_ids or not eid.isdigit() or len(eid) != 6 or not email:
            result["conflict"].append((eid, "invalid or duplicate input"))
            continue
        seen_ids.add(eid)
        if eid in existing:
            _, old_name, old_dept, _ = existing[eid]
            if old_name == name and old_dept == dept:
                result["same"].append(eid)
            else:
                result["conflict"].append((eid, "ID exists with different data"))
            continue
        if email.casefold() in emails:
            result["conflict"].append((eid, "email collision"))
            continue
        emails[email.casefold()] = eid
        result["insert"].append((eid, name, dept, email))
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    rows = json.loads(Path(args.input).read_text(encoding="utf-8"))
    db = Path(args.db)
    with sqlite3.connect(db) as connection:
        result = plan(connection, rows)
    print(f"insert={len(result['insert'])} same={len(result['same'])} "
          f"conflict={len(result['conflict'])}")
    for eid, reason in result["conflict"]:
        print(f"conflict {eid}: {reason}")
    if not args.apply:
        print("dry run; nothing written")
        return 1 if result["conflict"] else 0
    if result["conflict"]:
        print("refusing to apply with conflicts")
        return 1
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    shutil.copy2(db, f"{db}.bak-{stamp}")
    with sqlite3.connect(db) as connection:
        connection.executemany(
            "INSERT INTO employees (employee_id, full_name, department, "
            "company_email, source_file, source_page, imported_at) "
            "VALUES (?, ?, ?, ?, 'manual-addition', 0, ?)",
            [(*row, stamp) for row in result["insert"]],
        )
    print("applied")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
