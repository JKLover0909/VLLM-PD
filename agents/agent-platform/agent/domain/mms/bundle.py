from __future__ import annotations
from agent_core.config import paths_for
from agent_core.domain_contract import DomainBundle
from agent_core.planning.spec import PlannerSpec
from domain.mms.intents import READ_WHITELIST
from domain.mms.llm import LLMClient
from domain.mms.service import MmsService

bundle = DomainBundle(
    domain_id="mms",
    paths=paths_for("mms"),
    llm_factory=lambda: LLMClient(),
    kb=None,
    service_factory=lambda **kw: MmsService(**kw),
    planner=PlannerSpec(
        read_tools=frozenset(READ_WHITELIST),
        write_kinds=frozenset(),
        gate=lambda text: False,
    ),
)
