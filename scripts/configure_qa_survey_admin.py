#!/usr/bin/env python3
"""Configure the dual-factor admin gate for `/qa-survey/results` in SQLite.

Reads the admin passcode from an interactive hidden prompt (`getpass`) or stdin,
and stores ONLY salted PBKDF2-HMAC-SHA256 key material plus allowlisted 6-digit
employee IDs inside `qa_survey.sqlite` (never prints the passcode).
"""

from __future__ import annotations

import argparse
import getpass
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.api.qa_survey import configure_admin_access_in_db  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--db",
        default="data/qa_survey.sqlite",
        help="Path to qa_survey.sqlite (default: data/qa_survey.sqlite).",
    )
    parser.add_argument(
        "--employee-id",
        action="append",
        dest="employee_ids",
        required=True,
        help="Allowlisted 6-digit employee ID (may be specified multiple times).",
    )
    parser.add_argument(
        "--key-stdin",
        action="store_true",
        help="Read the admin passcode from stdin instead of prompting interactively.",
    )
    args = parser.parse_args(argv)

    if args.key_stdin:
        admin_key = sys.stdin.readline().strip()
    else:
        admin_key = getpass.getpass("Enter QA survey admin passcode (min 8 chars): ").strip()

    configure_admin_access_in_db(
        Path(args.db),
        allowed_employee_ids=args.employee_ids,
        admin_key=admin_key,
    )
    print(f"Configured QA survey admin gate in: {args.db}")
    print(f"Allowed employee count: {len(set(args.employee_ids))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
