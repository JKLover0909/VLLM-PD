"""Build the decompose prompt, call the domain LLM once, validate the result."""
from __future__ import annotations

from typing import Callable

from .spec import PlannerSpec
from .todo import DecomposeError, Part, parse_parts

__all__ = ["DecomposeError", "decompose"]


def _messages(text: str, spec: PlannerSpec) -> list[dict]:
    allowed_reads = ", ".join(sorted(spec.read_tools)) or "none"
    allowed_writes = ", ".join(sorted(spec.write_kinds)) or "none"
    schema = (
        "Reply with a single JSON object and nothing else: "
        '{"parts": [{"id": 1, "type": "read", "tool": "<allowed read tool>", '
        '"args": {}, "depends_on": [], "status": "pending"}, '
        '{"id": 2, "type": "write", "kind": "<allowed write kind>", '
        '"target": "...", "depends_on": [1], "status": "pending"}]}. '
        f"Allowed read tools: {allowed_reads}. Allowed write kinds: {allowed_writes}. "
        f"Return at most {spec.max_parts} parts. A write part lists in depends_on the id "
        "of the read part whose results it needs; use [] when it needs none."
    )
    system = ("Split the user message into independent read and write parts. "
              + spec.domain_hint + " " + schema)
    return [{"role": "system", "content": system}, {"role": "user", "content": text}]


def decompose(text: str, spec: PlannerSpec,
              llm_call: Callable[[list[dict]], dict]) -> list[Part]:
    """One LLM call; bad JSON or payload shape raises ``DecomposeError``."""
    try:
        payload = llm_call(_messages(text, spec))
    except DecomposeError:
        raise
    except Exception as exc:  # noqa: BLE001 - invalid JSON falls back to today's flow
        raise DecomposeError(str(exc)) from exc
    return parse_parts(payload, spec)
