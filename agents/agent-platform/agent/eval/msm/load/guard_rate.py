"""Count guard and LLM events in trace JSONL files."""
from __future__ import annotations

import json
import sys
from pathlib import Path


def count(path: str | Path) -> dict:
    events = {"llm": 0, "force_tool": 0, "fake_action": 0, "claim_fixed": 0}
    mapping = {"llm": "llm", "guard.force_tool": "force_tool",
               "guard.fake_action": "fake_action", "guard.claim_fixed": "claim_fixed"}
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            try:
                event = json.loads(line).get("event")
            except (json.JSONDecodeError, AttributeError):
                continue
            if event in mapping:
                events[mapping[event]] += 1
    return events


def main(paths):
    totals = {key: 0 for key in ("llm", "force_tool", "fake_action", "claim_fixed")}
    for path in paths:
        result = count(path)
        print(f"{path}: {result}")
        for key, value in result.items():
            totals[key] += value
    print(f"total: {totals}")


if __name__ == "__main__":
    main(sys.argv[1:])
