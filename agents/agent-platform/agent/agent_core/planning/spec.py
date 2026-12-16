"""Per-domain planner declaration. Pure data, no domain or LLM imports."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class PlannerSpec:
    read_tools: frozenset[str]
    write_kinds: frozenset[str]      # empty = read-only domain
    gate: Callable[[str], bool]      # non-default field before defaults
    max_parts: int = 4
    domain_hint: str = ""
    resolve_target: Callable[[str, list[dict]], str | None] | None = None
