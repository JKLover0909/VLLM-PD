"""LangGraph node factory that runs the planner after the domain's plan node."""
from __future__ import annotations

from typing import Callable

from ..audit.trace import log
from .decompose import DecomposeError, decompose
from .spec import PlannerSpec
from .todo import to_records


def _text(state: dict) -> str:
    return str((state.get("input") or {}).get("text") or state.get("text") or "")


def make_decompose_node(spec: PlannerSpec,
                        llm_call: Callable[[list[dict]], dict]) -> Callable[[dict], dict]:
    """Build a node: gate false or an invalid payload leaves the state untouched.

    On success the read parts replace ``workflow`` (the shape the existing
    executor consumes) and every part is stored in ``todo``.
    """
    def node(state: dict) -> dict:
        text = _text(state)
        if not spec.gate(text):
            return {}
        try:
            parts = decompose(text, spec, llm_call)
        except DecomposeError as exc:
            log("decompose.invalid", error=str(exc))
            return {}
        return {
            "workflow": [{"tool": p.tool, "args": p.args} for p in parts if p.type == "read"],
            "todo": to_records(parts),
        }

    return node
