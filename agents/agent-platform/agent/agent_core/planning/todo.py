"""Part model, payload validation and part-state transitions for the shared planner."""
from __future__ import annotations

from dataclasses import dataclass, field

from .spec import PlannerSpec


class DecomposeError(ValueError):
    """Raised when a decompose payload is structurally invalid or unsafe."""


@dataclass
class Part:
    id: int
    type: str                       # "read" | "write"
    status: str = "pending"         # "pending" | "done" | "skipped"
    tool: str | None = None         # required when type == "read"
    args: dict = field(default_factory=dict)
    kind: str | None = None         # required when type == "write"
    target: str = ""
    depends_on: list[int] = field(default_factory=list)


_RECORD_KEYS = ("id", "type", "status", "tool", "args", "kind", "target", "depends_on")
_TERMINAL = frozenset({"done", "skipped"})


def parse_parts(payload: dict, spec: PlannerSpec) -> list[Part]:
    """Validate a decompose payload against the spec; drop duplicate ids.

    Raises ``DecomposeError`` for a bad shape, an unknown tool/kind, a bad part
    type or more than ``spec.max_parts`` distinct parts.
    """
    if not isinstance(payload, dict):
        raise DecomposeError("payload must be an object")
    raw = payload.get("parts")
    if not isinstance(raw, list):
        raise DecomposeError("parts must be a list")

    parts: list[Part] = []
    seen: set[int] = set()
    for item in raw:
        if not isinstance(item, dict):
            raise DecomposeError("part must be an object")
        pid = item.get("id")
        if not isinstance(pid, int) or isinstance(pid, bool):
            raise DecomposeError("part id must be an integer")
        if pid in seen:
            continue
        ptype = item.get("type")
        if ptype not in ("read", "write"):
            raise DecomposeError("part type must be read or write")

        tool: str | None = None
        kind: str | None = None
        args: dict = {}
        if ptype == "read":
            tool = item.get("tool")
            if not isinstance(tool, str) or tool not in spec.read_tools:
                raise DecomposeError("unknown read tool")
            args = item.get("args") or {}
            if not isinstance(args, dict):
                raise DecomposeError("read args must be an object")
        else:
            kind = item.get("kind")
            if not isinstance(kind, str) or kind not in spec.write_kinds:
                raise DecomposeError("unknown write kind")

        depends = item.get("depends_on") or []
        if not isinstance(depends, list):
            raise DecomposeError("depends_on must be a list")

        parts.append(Part(
            id=pid,
            type=ptype,
            status="pending",
            tool=tool,
            args=dict(args),
            kind=kind,
            target=str(item.get("target") or ""),
            depends_on=[d for d in depends if isinstance(d, int) and not isinstance(d, bool)],
        ))
        seen.add(pid)

    if len(parts) > spec.max_parts:
        raise DecomposeError("too many parts")
    return parts


def to_records(parts: list[Part]) -> list[dict]:
    """Serialise parts into checkpointer-safe records."""
    return [{key: getattr(p, key) for key in _RECORD_KEYS} for p in parts]


def from_records(records: list[dict]) -> list[Part]:
    """Rebuild parts from persisted records, ignoring unknown keys."""
    out: list[Part] = []
    for record in records:
        data = {k: v for k, v in record.items() if k in _RECORD_KEYS}
        data.setdefault("status", "pending")
        data.setdefault("args", {})
        data.setdefault("target", "")
        data.setdefault("depends_on", [])
        out.append(Part(**data))
    return out


def render_pending(parts: list[Part]) -> str:
    """Model note for every turn while parts are pending.

    Lists only pending parts by id; skipped parts are reported without their id
    so the model is told they were skipped but does not reopen them.
    """
    pending = [p for p in parts if p.status == "pending"]
    skipped = [p for p in parts if p.status == "skipped"]
    if not pending and not skipped:
        return ""
    lines = ["Pending request parts. Handle one write part at a time; reads use the read tools."]
    for p in pending:
        if p.type == "write":
            lines.append(f"- part {p.id}: write {p.kind}, target {p.target}")
        else:
            lines.append(f"- part {p.id}: read {p.tool} with {p.args}")
    if skipped:
        lines.append("Some parts were skipped because their target could not be resolved.")
    return "\n".join(lines)


def mark_done(parts: list[Part], kind: str, target: str) -> list[Part]:
    """Mark the first pending write part with ``kind`` (and matching target) done."""
    for p in parts:
        if p.type != "write" or p.status != "pending" or p.kind != kind:
            continue
        if target and p.target and str(target) != p.target:
            continue
        p.status = "done"
        if target and not p.target:
            p.target = str(target)
        break
    return parts


def skip_unresolved(parts: list[Part], part_id: int) -> list[Part]:
    """Mark one part skipped because its dependent target could not be resolved."""
    for p in parts:
        if p.id == part_id:
            p.status = "skipped"
    return parts


def clear_todo(state: dict) -> dict:
    """Return ``state`` with an empty todo list (explicit thread reset)."""
    state["todo"] = []
    return state


def apply_read_results(parts: list[Part], read_results: list[dict],
                       spec: PlannerSpec) -> list[Part]:
    """Resolve dependent write targets from read results, or skip them.

    A ``None`` result from ``spec.resolve_target`` (zero or ambiguous candidates)
    skips the part; it is never guessed.
    """
    resolve = spec.resolve_target
    for p in parts:
        if p.status != "pending" or p.type != "write" or not p.depends_on:
            continue
        resolved = resolve(p.target, read_results) if resolve else None
        if not resolved:
            skip_unresolved(parts, p.id)
        else:
            p.target = str(resolved)
    return parts


def attribute_pending(parts: list[Part], pending: dict[str, dict]) -> list[Part]:
    """Mark write parts done for pending cards reported by the domain."""
    for item in pending.values():
        if not isinstance(item, dict):
            continue
        kind = item.get("kind")
        if not kind:
            continue
        target = item.get("machine_id") or item.get("target") or item.get("entity_id") or ""
        mark_done(parts, str(kind), str(target))
    return parts


def all_terminal(parts: list[Part]) -> bool:
    """True when every part is done or skipped (empty todo is terminal)."""
    return all(p.status in _TERMINAL for p in parts)
