#!/usr/bin/env python
"""Live replay of the S10 defects: a two-turn thread (D1/D2) and "chưa hoàn thành bước 5" (D3).

Run from agent/:  .venv/bin/python -I eval/route_bench/run_live_defects.py --runs 6
Read-only questions only. Credentials come from FIVEM1E_BENCH_USER / FIVEM1E_BENCH_PASSWORD (shell only,
never printed). Thread DBs and logs go to one fresh temp dir, set before any agent_core/domain import.
"""
import argparse
import os
import sys
import tempfile
from pathlib import Path

AGENT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AGENT_DIR))

THREAD = (
    "bộ phận Khoan laser, X-Via / Laser X-Via drilling có báo cáo nào đang kẹt? bước nào xử lý chậm nhất",
    "bước nào đang xử lý chậm nhất",
)
NOT_DONE = "Báo cáo chưa hoàn thành bước 5"


def isolate() -> Path:
    root = Path(tempfile.mkdtemp(prefix="route_bench_"))
    os.environ["AGENT_DATA_DIR"] = str(root / "data")
    os.environ["AGENT_LOG_DIR"] = str(root / "logs")
    os.environ["AGENT_DB"] = str(root / "data" / "threads.sqlite")
    os.environ["EMBEDDING_CACHE_DIR"] = str(root / "cache")
    return root


def turn(svc, client, thread_id: str, question: str) -> tuple[list[tuple[str, dict]], str]:
    calls, answer = [], ""
    for event in svc.ask_stream(client, thread_id, question):
        if event.get("type") == "tool_start":
            calls.append((event.get("tool"), event.get("args") or {}))
        elif event.get("type") == "done":
            answer = (event.get("result") or {}).get("answer") or ""
        elif event.get("type") == "error":
            answer = f"ERROR {event.get('code')}"
    return calls, answer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=6)
    args = ap.parse_args()
    root = isolate()
    from agent_core.config import load_env
    load_env(AGENT_DIR / ".env")
    from langgraph.checkpoint.memory import MemorySaver
    from domain.fivem1e.client import Fivem1eClient
    from domain.fivem1e.guards import FALLBACK_NO_DATA
    from domain.fivem1e.service import Fivem1eService

    client = Fivem1eClient(os.environ["FIVEM1E_BENCH_USER"], os.environ["FIVEM1E_BENCH_PASSWORD"])
    svc = Fivem1eService(checkpointer=MemorySaver())
    fallbacks = scoped = not_done = 0
    for run in range(1, args.runs + 1):
        for i, question in enumerate(THREAD, start=1):
            calls, answer = turn(svc, client, f"s10:thread:{run}", question)
            fallbacks += answer == FALLBACK_NO_DATA or answer.startswith("ERROR")
            if i == 2 and any(t == "count_reports" and a.get("department") == "B01" for t, a in calls):
                scoped += 1
            print(f"thread run{run} turn{i} fallback={answer == FALLBACK_NO_DATA} calls={calls}", flush=True)
            print(f"    {answer[:200]!r}", flush=True)
    for run in range(1, args.runs + 1):
        calls, answer = turn(svc, client, f"s10:notdone:{run}", NOT_DONE)
        statuses = sorted(str(a.get("status")) for t, a in calls if t == "list_reports_by_step")
        not_done += statuses == ["0", "1"]
        print(f"notdone run{run} statuses={statuses}", flush=True)
        print(f"    {answer[:200]!r}", flush=True)
    print(f"summary runs={args.runs} fallbacks={fallbacks} turn2_scoped_B01={scoped} "
          f"not_done_both_statuses={not_done} storage={root}", flush=True)


if __name__ == "__main__":
    main()
