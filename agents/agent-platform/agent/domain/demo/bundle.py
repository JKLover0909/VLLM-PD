"""Demo domain bundle: greeting-only, no LLM, no KB, no network."""
from __future__ import annotations

from agent_core.config import paths_for
from agent_core.domain_contract import DomainBundle
from agent_core.planning.spec import PlannerSpec
from domain.demo.service import DemoService

bundle = DomainBundle(
    domain_id="demo",
    paths=paths_for("demo"),
    llm_factory=lambda: (lambda prompt: "Xin chào từ Demo Agent!"),
    kb=None,
    service_factory=lambda **kw: DemoService(**kw),
    # Declaration-only adopter: no read tools and no write kinds, gate never fires.
    planner=PlannerSpec(read_tools=frozenset(), write_kinds=frozenset(), gate=lambda text: False),
)
