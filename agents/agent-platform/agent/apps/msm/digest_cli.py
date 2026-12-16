"""Xuất Bản tin buổi sáng (daily digest) — CHỈ đọc, CHỈ in/ghi file, KHÔNG gửi email.

    python3 agent/apps/msm/digest_cli.py [--user U --password P] [--pic PIC] [--format md|html] [--out FILE]
"""
from __future__ import annotations

import argparse
import getpass
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # agent/
from domain.msm import config, trace  # noqa: E402
from domain.msm.client import MsmClient  # noqa: E402
from domain.msm.insight import digest  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description="Xuất Bản tin buổi sáng MSM (chỉ đọc, không gửi email).")
    ap.add_argument("--user", default=config.MSM_USER)
    ap.add_argument("--password", default=config.MSM_PASSWORD)
    ap.add_argument("--pic", default=None, help="mã PIC cần lọc (bỏ trống = tài khoản hiện tại; admin = toàn bộ)")
    ap.add_argument("--format", choices=("md", "html"), default="md")
    ap.add_argument("--out", default=None, help="file đầu ra (bỏ trống = in ra stdout)")
    a = ap.parse_args()

    trace.set_sink(config.LOG_DIR / "digest_trace.jsonl")
    pw = a.password or getpass.getpass(f"Mật khẩu MSM cho {a.user}: ")
    client = MsmClient(a.user, pw)
    client.signin()
    d = digest.build_digest(client, a.pic)
    text = digest.render_markdown(d) if a.format == "md" else digest.render_html(d)
    if a.out:
        Path(a.out).write_text(text, encoding="utf-8")
        print(f"Đã ghi bản tin ({a.format}) → {a.out}")
    else:
        print(text)


if __name__ == "__main__":
    main()
