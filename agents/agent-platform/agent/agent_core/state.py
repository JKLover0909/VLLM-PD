"""Graph state, runtime context and state <-> toolbox bridging.

The channel names are kept byte-for-byte compatible with checkpoints written by
the legacy MSM engine (``threads.sqlite``) so an existing conversation can be
resumed by the generic engine without a migration.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any, TypedDict

from .llm import LLM
from .safety.gate import ActionStep, PendingAction, expires_at
from .tools.base import BaseToolbox


def _reads(old, new):
    """Reducer for the parallel read branch: collect results; ``None`` clears."""
    if new is None:
        return []
    return list(old or []) + list(new)


class State(TypedDict, total=False):
    # ---- persistent across turns -------------------------------------------
    history: list[dict]
    entities: list[str]
    active_set: list[str]
    active_age: int
    pending_intent: str
    uploads: list[dict]
    pending: dict[str, dict]
    inflight: dict[str, dict]
    answers: dict[str, dict]
    todo: list[dict]                # planner parts: persistent, never in a reset dict

    # ---- reset at the start of every turn ----------------------------------
    input: dict
    text: str
    linked: list[str]
    targets: list[str]
    coref_ask: str
    used_active: bool
    resolution_ids: list[str]
    msgs: list[dict]
    tools_mode: str
    step: int
    calls: list[dict]
    pending_ids: list[str]
    answer: str
    nudge_text: str
    retried: bool
    result: dict | None
    message_id: str
    reads: Annotated[list, _reads]
    workflow: list
    plan_ran: bool
    plan_calls: int
    doc_grounded: bool
    has_docs: bool
    fallback: bool


@dataclass
class Ctx:
    """Per-invocation dependencies handed to graph nodes by LangGraph."""

    tb: BaseToolbox
    llm: LLM
    ctx: list[dict] | None = None
    ctx_prefix: list[dict] = field(default_factory=list)
    ctx_note: str = ""


def action_to_dict(action: PendingAction) -> dict[str, Any]:
    """Serialise a pending action into a JSON/msgpack-safe mapping.

    ``preview`` is included when the domain action exposes one, matching the
    shape already persisted by the legacy engine.
    """
    data: dict[str, Any] = {
        "action_id": action.id,
        "planner": action.planner,
        "params": action.params,
        "kind": action.kind,
        "entity_id": action.entity_id,
        "summary": action.summary,
        "created": action.created,
        "expires_at": expires_at(action.created),
        "note_suffix": action.note_suffix,
        "steps": [{"api": s.api, "verb": s.verb, "payload": s.payload, "why": s.why}
                  for s in action.steps],
    }
    preview = getattr(action, "preview", None)
    if callable(preview):
        data["preview"] = preview()
    return data


def action_from_dict(data: dict[str, Any]) -> PendingAction:
    """Rebuild a pending action from a persisted mapping.

    Accepts the legacy ``machine_id`` key as an alias of ``entity_id`` so old
    ``threads.sqlite`` rows deserialize unchanged.
    """
    entity_id = data.get("entity_id")
    if entity_id is None:
        entity_id = data.get("machine_id", "")
    steps = [ActionStep(s["api"], s["verb"], s["payload"], s["why"])
             for s in data.get("steps") or []]
    kwargs: dict[str, Any] = {
        "kind": data["kind"],
        "entity_id": entity_id,
        "summary": data["summary"],
        "steps": steps,
        "verify": None,
        "planner": data.get("planner", ""),
        "params": data.get("params") or {},
        "note_suffix": data.get("note_suffix", ""),
        "created": data["created"],
    }
    action_id = data.get("action_id") or data.get("id")
    if action_id:
        kwargs["id"] = action_id
    return PendingAction(**kwargs)


def load_tb(tb: BaseToolbox, state: dict) -> None:
    """Load persisted actions and uploads into the toolbox (bytes read from disk)."""
    tb.pending = {key: action_from_dict(value)
                  for key, value in (state.get("pending") or {}).items()}
    tb.inflight = {key: action_from_dict(value)
                   for key, value in (state.get("inflight") or {}).items()}
    uploads = []
    for upload in state.get("uploads") or []:
        item = dict(upload)
        if item.get("path"):
            path = Path(item["path"])
            if path.exists():
                item["data"] = path.read_bytes()
        uploads.append(item)
    tb.uploads = uploads


def dump_tb(tb: BaseToolbox) -> dict:
    """State channels owned by the toolbox; upload bytes are never persisted."""
    return {
        "uploads": [{k: v for k, v in upload.items() if k != "data"}
                    for upload in tb.uploads],
        "pending": {key: action_to_dict(action) for key, action in tb.pending.items()},
        "inflight": {key: action_to_dict(action) for key, action in tb.inflight.items()},
    }
