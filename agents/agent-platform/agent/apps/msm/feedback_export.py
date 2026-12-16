"""Xuất góp ý ra stdout: python agent/apps/msm/feedback_export.py --format csv|jsonl [--db PATH]."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # agent/
from domain.msm import config  # noqa: E402
from domain.msm.feedback import FIELDS, FeedbackStore  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Xuất góp ý của trang dùng thử")
    ap.add_argument("--format", choices=("csv", "jsonl"), default="csv")
    ap.add_argument("--db", default=str(config.DATA_DIR / "feedback.sqlite"),
                    help="đường dẫn feedback.sqlite (mặc định agent/data/msm/feedback.sqlite)")
    args = ap.parse_args(argv)

    rows = FeedbackStore(Path(args.db)).all()
    if args.format == "jsonl":
        for row in rows:
            print(json.dumps(row, ensure_ascii=False))
        return 0

    writer = csv.DictWriter(sys.stdout, fieldnames=list(FIELDS))
    writer.writeheader()
    writer.writerows(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
