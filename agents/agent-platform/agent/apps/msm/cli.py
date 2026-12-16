"""Chat CLI với MSM Agent.  python3 agent/apps/msm/cli.py [--user U --password P] [-v]
Gõ 'xác nhận' (hoặc 'ok') để thực thi thao tác vừa soạn; 'huỷ' để bỏ."""
from __future__ import annotations

import argparse
import getpass
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # agent/
from domain.msm import config, trace  # noqa: E402
from domain.msm.agent import Agent  # noqa: E402
from domain.msm.client import MsmClient  # noqa: E402
from domain.msm.tools import Toolbox  # noqa: E402

CONFIRM = {"xác nhận", "xac nhan", "ok", "đồng ý", "yes", "y"}
CANCEL = {"huỷ", "hủy", "huy", "cancel", "no"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", default=config.MSM_USER)
    ap.add_argument("--password", default=config.MSM_PASSWORD)
    ap.add_argument("-v", action="store_true")
    a = ap.parse_args()
    trace.VERBOSE = a.v
    trace.set_sink(config.LOG_DIR / "cli_trace.jsonl")
    pw = a.password or getpass.getpass(f"Mật khẩu MSM cho {a.user}: ")
    client = MsmClient(a.user, pw)
    info = client.signin()
    agent = Agent(Toolbox(client))
    print(f"MSM Agent — đăng nhập {info.get('fullName')} ({a.user}). Ctrl+C để thoát.")
    pending: list[str] = []
    while True:
        try:
            q = input("\nBạn> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q:
            continue
        if pending and q.lower() in CONFIRM:
            out = agent.confirm(pending.pop())
            print("Agent>", out["answer"])
            if out["pending_ids"]:
                pending = out["pending_ids"][-1:]
            continue
        if pending and q.lower() in CANCEL:
            agent.tb.pending.pop(pending.pop(), None)
            print("Agent> Đã huỷ, không ghi gì.")
            continue
        out = agent.ask(q)
        pending = out["pending_ids"][-1:]
        print("Agent>", out["answer"])


if __name__ == "__main__":
    main()
