"""Xuất Bản tin tổng hợp sự cố bất thường — CHỈ đọc, CHỈ in/ghi file.

    python3 agent/apps/abnormal/digest_cli.py [--user U --password P] [--format md|html|json] [--out FILE]
"""
from __future__ import annotations

import argparse
import getpass
import json
import sys
from pathlib import Path

# Thêm agent/ vào sys.path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from domain.abnormal import config
from domain.abnormal.client import AbnormalClient
from domain.abnormal.insight import build_digest, render_markdown, render_html


def main():
    ap = argparse.ArgumentParser(description="Xuất Bản tin tổng hợp bất thường MES (chỉ đọc).")
    ap.add_argument("--user", default=config.MES_USER)
    ap.add_argument("--password", default=config.MES_PASSWORD)
    ap.add_argument("--format", choices=("md", "html", "json"), default="md")
    ap.add_argument("--out", default=None, help="File đầu ra (bỏ trống = in ra màn hình)")
    a = ap.parse_args()

    pw = a.password or getpass.getpass(f"Mật khẩu MES cho {a.user}: ")
    client = AbnormalClient(username=a.user, password=pw)
    client.signin()
    d = build_digest(client)

    if a.format == "md":
        text = render_markdown(d)
    elif a.format == "html":
        text = render_html(d)
    else:
        text = json.dumps(d, ensure_ascii=False, indent=2)

    if a.out:
        Path(a.out).write_text(text, encoding="utf-8")
        print(f"Đã ghi bản tin ({a.format}) -> {a.out}")
    else:
        print(text)


if __name__ == "__main__":
    main()
