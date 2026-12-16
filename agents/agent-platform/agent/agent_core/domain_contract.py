from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from agent_core.config import DomainPaths
from agent_core.planning.spec import PlannerSpec


@dataclass(frozen=True)
class DomainBundle:
    domain_id: str
    paths: DomainPaths
    llm_factory: Callable[[], Any]
    kb: Any | None
    service_factory: Callable[..., Any]
    planner: PlannerSpec | None = None
