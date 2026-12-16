"""Shared code-driven routing invariants: read-only whitelist, dedupe, cap, message shape, per-round cap.

Pure stdlib. Never runs tools, never emits events, holds no write logic.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence


@dataclass(frozen=True)
class CallSpec:
    tool: str
    args: dict[str, Any] = field(default_factory=dict)

    def key(self) -> str:
        return self.tool + json.dumps(self.args, sort_keys=True, ensure_ascii=False, default=str)


@dataclass
class PlanResult:
    calls: list[CallSpec]
    rejected: list[tuple[CallSpec, str]]

    def trace(self) -> dict[str, Any]:
        return {
            "planned": [{"tool": c.tool, "args": c.args} for c in self.calls],
            "rejected": [[c.tool, reason] for c, reason in self.rejected],
        }


def _spec(item: CallSpec | Mapping[str, Any]) -> CallSpec:
    if isinstance(item, CallSpec):
        return item
    return CallSpec(str(item.get("tool") or ""), dict(item.get("args") or {}))


def finalize(specs: Iterable[CallSpec | Mapping[str, Any]], *, allowed: frozenset[str],
             max_calls: int) -> PlanResult:
    """Keep allowed, unique calls in input order, at most ``max_calls``.

    Checks per call, in this order: not_allowed, duplicate, over_cap.
    """
    calls: list[CallSpec] = []
    rejected: list[tuple[CallSpec, str]] = []
    seen: set[str] = set()
    for item in specs:
        spec = _spec(item)
        if spec.tool not in allowed:
            rejected.append((spec, "not_allowed"))
        elif spec.key() in seen:
            rejected.append((spec, "duplicate"))
        elif len(calls) >= max_calls:
            rejected.append((spec, "over_cap"))
        else:
            seen.add(spec.key())
            calls.append(spec)
    return PlanResult(calls, rejected)


def tool_calls(specs: Sequence[CallSpec], ids: Sequence[str]) -> list[dict[str, Any]]:
    """OpenAI-style tool_calls, one per spec, with the given ids."""
    return [
        {
            "id": call_id,
            "type": "function",
            "function": {"name": spec.tool, "arguments": json.dumps(spec.args, ensure_ascii=False)},
        }
        for spec, call_id in zip(specs, ids, strict=True)
    ]


def exchange(specs: Sequence[CallSpec], ids: Sequence[str], contents: Sequence[str], *,
             batched: bool, with_name: bool) -> list[dict[str, Any]]:
    """Synthetic assistant tool-call message(s) plus one tool message per call.

    batched=True: one assistant message holding every call, then the tool messages.
    batched=False: assistant + tool for each call in turn.
    """
    calls = tool_calls(specs, ids)

    def reply(spec: CallSpec, call_id: str, content: str) -> dict[str, Any]:
        msg: dict[str, Any] = {"role": "tool", "tool_call_id": call_id}
        if with_name:
            msg["name"] = spec.tool
        msg["content"] = content
        return msg

    replies = [reply(s, i, c) for s, i, c in zip(specs, ids, contents, strict=True)]
    if batched:
        return [{"role": "assistant", "content": "", "tool_calls": calls}, *replies]
    out: list[dict[str, Any]] = []
    for call, msg in zip(calls, replies):
        out += [{"role": "assistant", "content": "", "tool_calls": [call]}, msg]
    return out


def _call_key(call: Mapping[str, Any]) -> str:
    """Dedupe key of one OpenAI-style tool call; arguments that are not valid JSON count as {}."""
    function = call.get("function") or {}
    raw = function.get("arguments") or "{}"
    try:
        args = json.loads(raw) if isinstance(raw, str) else dict(raw)
    except Exception:  # noqa: BLE001
        args = {}
    if not isinstance(args, dict):
        args = {}
    return CallSpec(str(function.get("name") or ""), args).key()


def cap_round(calls: Sequence[dict[str, Any]], *, seen: set[str], limit: int
              ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split one LLM round into (run, refused).

    A call is refused when its key is in ``seen`` (an earlier call this turn or this round)
    or when ``limit`` calls already run this round. ``seen`` gains the keys of calls that run.
    """
    run: list[dict[str, Any]] = []
    refused: list[dict[str, Any]] = []
    for call in calls:
        key = _call_key(call)
        if key in seen or len(run) >= limit:
            refused.append(call)
            continue
        seen.add(key)
        run.append(call)
    return run, refused
