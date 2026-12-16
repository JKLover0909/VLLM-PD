"""Append-only audit log for confirmed write actions (JSON lines)."""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

from .. import config
from .trace import log


def audit(user: str, action: Any, result: dict, path: Path | None = None) -> dict:
    """Write one audit row for a confirmed action and return it."""
    target = Path(path) if path is not None else config.LOG_DIR / "audit.jsonl"
    target.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "ts": dt.datetime.now().isoformat(timespec="seconds"),
        "user": user,
        "channel": "AGENT",
        "action_id": action.id,
        "kind": action.kind,
        "entityId": action.entity_id,
        "summary": action.summary,
        "steps": [{"api": s.api, "verb": s.verb, "payload": s.payload} for s in action.steps],
        "requestIds": [d.get("requestId") for d in result.get("steps", [])],
        "ok": result.get("ok"),
        "failed_step": result.get("failed_step"),
        "verified": (result.get("verification") or {}).get("ok"),
    }
    with target.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
    return row


def audit_safe(user: str, action: Any, result: dict, path: Path | None = None) -> dict | None:
    """Audit without letting a logging failure break an already executed action."""
    try:
        return audit(user, action, result, path)
    except Exception as e:  # noqa: BLE001
        log("audit.failed", id=getattr(action, "id", None), error=str(e)[:200])
        return None
