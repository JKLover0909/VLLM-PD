"""Chat CLI với Abnormal Agent trên terminal.

    python3 agent/apps/abnormal/cli.py [--user U --password P]
"""
from __future__ import annotations

import argparse
import getpass
import sys
from pathlib import Path

# Thêm agent/ vào sys.path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from domain.abnormal import config
from domain.abnormal.client import AbnormalClient
from domain.abnormal.service import AbnormalService

CONFIRM = {"xác nhận", "xac nhan", "ok", "đồng ý", "yes", "y"}
CANCEL = {"huỷ", "hủy", "huy", "cancel", "no"}


def main():
    ap = argparse.ArgumentParser(description="Chat dòng lệnh với Abnormal Agent.")
    ap.add_argument("--user", default=config.MES_USER)
    ap.add_argument("--password", default=config.MES_PASSWORD)
    a = ap.parse_args()

    pw = a.password or getpass.getpass(f"Mật khẩu MES cho {a.user}: ")
    client = AbnormalClient(username=a.user, password=pw)
    info = client.signin()
    user_display = info.get("user", {}).get("fullName") or a.user

    svc = AbnormalService()
    tid = svc.create_thread(a.user, "CLI Session")

    print(f"Abnormal Agent — Đăng nhập {user_display} ({a.user}). Ctrl+C để thoát.")
    while True:
        try:
            q = input("\nBạn> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nĐã thoát.")
            break
        if not q:
            continue

        res = svc.ask(client=client, thread_id=tid, message=q)
        print("Agent>", res.get("answer", ""))


if __name__ == "__main__":
    main()
