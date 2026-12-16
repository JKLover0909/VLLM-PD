from __future__ import annotations

from agent_core.config import paths_for
from agent_core.domain_contract import DomainBundle
from agent_core.planning.spec import PlannerSpec
from domain.fivem1e.llm import LLMClient
from domain.fivem1e.service import Fivem1eService
from domain.fivem1e.tools.registry import TOOLS

bundle = DomainBundle(
    domain_id="fivem1e",
    paths=paths_for("fivem1e"),
    llm_factory=lambda: LLMClient(),
    kb=None,
    service_factory=lambda **kw: Fivem1eService(**kw),
    # Declaration-only: registry tools are the read vocabulary, no write kinds and gate never fires.
    planner=PlannerSpec(
        read_tools=frozenset(TOOLS),
        write_kinds=frozenset(),
        gate=lambda text: False,
    ),
)
