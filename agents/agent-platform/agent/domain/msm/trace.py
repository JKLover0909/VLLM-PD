"""Trace/audit tối giản: mọi tool call, API call, quyết định guardrail đều ghi lại (JSON lines)."""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

TRACE: list[dict] = []
_sink: Path | None = None
VERBOSE = False


def set_sink(path: Path | None) -> None:
    global _sink
    _sink = path
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)


def log(event: str, **kw) -> dict:
    row = {"ts": dt.datetime.now().isoformat(timespec="milliseconds"), "event": event, **kw}
    TRACE.append(row)
    if _sink:
        with _sink.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
    if VERBOSE:
        print(f"  · {event} {json.dumps(kw, ensure_ascii=False, default=str)[:200]}")
    return row
