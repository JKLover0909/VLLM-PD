"""Đo tải Agent API v1 bằng các câu hỏi CHỈ ĐỌC (SC-003).

Mỗi người ảo: đăng nhập bằng tài khoản MSM (luân phiên `MSM_USER` và
`EVAL_VIEW_USER` trong `agent/.env`), tạo 1 hội thoại, rồi hỏi liên tục danh sách
câu hỏi chỉ đọc cho tới khi hết thời gian. Script KHÔNG BAO GIỜ gửi câu yêu cầu ghi.

    agent/.venv/bin/python agent/eval/load/bench_service.py \
        --base http://127.0.0.1:8720 --users 8 --minutes 5

Đạt SC-003 khi 0 lỗi và p95 ≤ 20 s; nếu không, script thoát mã 1.
"""
from __future__ import annotations

import argparse
import datetime as dt
import math
import os
import statistics
import sys
import threading
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[3]           # agent/
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from domain.msm import config  # noqa: E402 — import để nạp agent/.env

RESULTS_DIR = Path(__file__).resolve().parent
P95_LIMIT_S = 20.0

# Danh sách CỐ ĐỊNH, chỉ đọc — không thêm câu yêu cầu ghi vào đây.
QUESTIONS = [
    "Tổng quan tình trạng thiết bị đo hôm nay thế nào?",
    "Những máy nào đang quá hạn hiệu chuẩn?",
    "Những máy nào sắp đến hạn hiệu chuẩn trong 30 ngày tới?",
    "Máy May11 đang ở bước nào trong quy trình?",
    "Kế hoạch hiệu chuẩn tháng 11/2026 gồm những máy nào?",
    "Kết quả MSA năm 2026 của máy HA-06-01 thế nào?",
    "Ai đang nhận email cảnh báo hiệu chuẩn?",
    "Quy trình phán định khi kết quả hiệu chuẩn không đạt là gì?",
]


def _accounts() -> list[tuple[str, str]]:
    """Các cặp tài khoản có trong môi trường, theo thứ tự luân phiên."""
    pairs: list[tuple[str, str]] = []
    for user_key, password_key in (("MSM_USER", "MSM_PASSWORD"),
                                   ("EVAL_VIEW_USER", "EVAL_VIEW_PASSWORD")):
        user = (os.getenv(user_key) or "").strip()
        password = os.getenv(password_key) or ""
        if user and password:
            pairs.append((user, password))
    return pairs


def _p95(values: list[float]) -> float:
    ordered = sorted(values)
    index = max(0, math.ceil(len(ordered) * 0.95) - 1)
    return ordered[index]


def _run_user(index: int, account: tuple[str, str], base: str, deadline: float,
              timeout: float, records: list[dict], lock: threading.Lock,
              think: float = 0.0) -> None:
    user, password = account

    def record(question: str, status: str, seconds: float, detail: str = "") -> None:
        with lock:
            records.append({"user": user, "question": question, "status": status,
                            "seconds": seconds, "detail": detail})

    session = requests.Session()
    t0 = time.perf_counter()
    try:
        resp = session.post(f"{base}/agent/login",
                            json={"username": user, "password": password}, timeout=timeout)
    except requests.RequestException as exc:
        record("(đăng nhập)", "EXC", time.perf_counter() - t0, str(exc)[:200])
        return
    if resp.status_code != 200:
        record("(đăng nhập)", str(resp.status_code), time.perf_counter() - t0,
               resp.text[:200])
        return
    headers = {"Authorization": f"Bearer {resp.json().get('token', '')}"}

    t0 = time.perf_counter()
    try:
        resp = session.post(f"{base}/agent/v1/threads", json={}, headers=headers,
                            timeout=timeout)
    except requests.RequestException as exc:
        record("(tạo hội thoại)", "EXC", time.perf_counter() - t0, str(exc)[:200])
        return
    if resp.status_code != 200:
        record("(tạo hội thoại)", str(resp.status_code), time.perf_counter() - t0,
               resp.text[:200])
        return
    thread_id = resp.json().get("thread_id") or ""
    if not thread_id:
        record("(tạo hội thoại)", "NO_ID", time.perf_counter() - t0, resp.text[:200])
        return

    url = f"{base}/agent/v1/threads/{thread_id}/messages"
    turn = index                                  # lệch câu đầu giữa các người ảo
    while time.monotonic() < deadline:
        question = QUESTIONS[turn % len(QUESTIONS)]
        t0 = time.perf_counter()
        try:
            resp = session.post(url, json={"message": question}, headers=headers,
                                timeout=timeout)
            elapsed = time.perf_counter() - t0
            detail = "" if resp.status_code == 200 else resp.text[:200]
            record(question, str(resp.status_code), elapsed, detail)
        except requests.RequestException as exc:
            record(question, "EXC", time.perf_counter() - t0, str(exc)[:200])
        turn += 1
        if think > 0 and time.monotonic() < deadline:
            time.sleep(think)                     # người thật đọc câu trả lời trước khi hỏi tiếp


def _report(base: str, users: int, minutes: float, records: list[dict],
            started: dt.datetime, think: float = 0.0) -> tuple[str, bool]:
    latencies = [r["seconds"] for r in records]
    errors = [r for r in records if r["status"] != "200"]
    by_status: dict[str, int] = {}
    for row in errors:
        by_status[row["status"]] = by_status.get(row["status"], 0) + 1

    lines = [
        f"# bench_service — {started:%Y-%m-%d %H:%M:%S}",
        f"base={base} users={users} minutes={minutes:g} think={think:g}s",
        f"câu hỏi/người: {len(QUESTIONS)} (chỉ đọc)",
        "",
        "user | câu hỏi | mã | giây",
        "--- | --- | --- | ---",
    ]
    lines += [f"{r['user']} | {r['question']} | {r['status']} | {r['seconds']:.2f}"
              for r in records]
    lines += ["", "# Tổng hợp"]
    if not latencies:
        lines += ["câu: 0", "lỗi: 0", "p50: —", "p95: —", "max: —",
                  "KẾT LUẬN: KHÔNG ĐẠT (không có câu nào hoàn tất)"]
        return "\n".join(lines), False

    p95 = _p95(latencies)
    lines += [
        f"câu: {len(latencies)}",
        f"lỗi: {len(errors)}" + (f" ({', '.join(f'{k}={v}' for k, v in sorted(by_status.items()))})"
                                  if by_status else ""),
        f"p50: {statistics.median(latencies):.2f} s",
        f"p95: {p95:.2f} s",
        f"max: {max(latencies):.2f} s",
    ]
    passed = not errors and p95 <= P95_LIMIT_S
    lines.append(f"KẾT LUẬN: {'ĐẠT' if passed else 'KHÔNG ĐẠT'} "
                 f"(yêu cầu: 0 lỗi, p95 ≤ {P95_LIMIT_S:g} s)")
    return "\n".join(lines), passed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Đo tải Agent API v1 bằng câu hỏi chỉ đọc (SC-003).")
    parser.add_argument("--base", default="http://127.0.0.1:8720",
                        help="Địa chỉ server agent đang chạy (mặc định %(default)s)")
    parser.add_argument("--users", type=int, default=8, help="Số người ảo (mặc định %(default)s)")
    parser.add_argument("--minutes", type=float, default=5.0,
                        help="Thời gian hỏi liên tục, phút (mặc định %(default)s)")
    parser.add_argument("--think", type=float, default=0.0,
                        help="Giây nghỉ giữa hai câu của một người (mô phỏng đọc câu trả lời; mặc định %(default)s)")
    parser.add_argument("--timeout", type=float, default=180.0,
                        help="Timeout mỗi request, giây (mặc định %(default)s)")
    args = parser.parse_args(argv)

    base = args.base.rstrip("/")
    accounts = _accounts()
    if not accounts:
        print("Thiếu tài khoản: đặt MSM_USER/MSM_PASSWORD (và EVAL_VIEW_USER/"
              "EVAL_VIEW_PASSWORD) trong agent/.env", file=sys.stderr)
        return 1
    if args.users < 1 or args.minutes <= 0:
        parser.error("--users phải ≥ 1 và --minutes phải > 0")

    started = dt.datetime.now()
    deadline = time.monotonic() + args.minutes * 60
    records: list[dict] = []
    lock = threading.Lock()
    threads = [threading.Thread(target=_run_user, daemon=True,
                                args=(i, accounts[i % len(accounts)], base, deadline,
                                      args.timeout, records, lock, args.think))
               for i in range(args.users)]
    print(f"bench_service: {args.users} người × {args.minutes:g} phút → {base}", flush=True)
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    report, passed = _report(base, args.users, args.minutes, records, started, args.think)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / f"results_service_{started:%Y%m%d_%H%M}.txt"
    out.write_text(report + "\n", encoding="utf-8")
    print("\n".join(report.splitlines()[-8:]))
    print(f"Đã ghi: {out}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
