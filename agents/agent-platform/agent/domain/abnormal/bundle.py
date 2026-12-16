from __future__ import annotations

from agent_core.config import paths_for
from agent_core.domain_contract import DomainBundle
from agent_core.planning.spec import PlannerSpec
from domain.abnormal.intents import READ_WHITELIST
from domain.abnormal.kb import KB
from domain.abnormal.llm import LLMClient
from domain.abnormal.service import AbnormalService

bundle = DomainBundle(
    domain_id="abnormal",
    paths=paths_for("abnormal"),
    llm_factory=lambda: LLMClient(),
    kb=None,
    service_factory=lambda **kw: AbnormalService(
        **{**{"db_path": paths_for("abnormal").agent_db}, **kw}
    ),
    # Declaration-only: read vocabulary is reused, no write kinds and gate never fires.
    planner=PlannerSpec(
        read_tools=READ_WHITELIST,
        write_kinds=frozenset(),
        gate=lambda text: False,
    ),
)
