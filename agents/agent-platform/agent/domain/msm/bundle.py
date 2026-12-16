from __future__ import annotations

from agent_core.config import paths_for
from agent_core.domain_contract import DomainBundle
from domain.msm.llm import LLM
from domain.msm.planner import SPEC
from domain.msm.service import AgentService

bundle = DomainBundle(
    domain_id="msm",
    paths=paths_for("msm"),
    llm_factory=LLM,
    kb=None,
    service_factory=lambda **kw: AgentService(**{**{"kb": None, "llm_factory": LLM}, **kw}),
    planner=SPEC,
)
