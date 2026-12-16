"""Guard the MSM domain module surface.

The legacy facade package is gone; every module now lives directly
under ``domain.msm``.
"""
from __future__ import annotations

import ast
import importlib
from pathlib import Path

import pytest

import agent_core.config as core_config
from agent_core.safety.fingerprint import compute_fingerprint
from agent_core.safety.gate import PendingAction as CorePendingAction
from agent_core.safety.guards import GuardRail

DOMAIN_DIR = Path(__file__).resolve().parents[2] / "domain" / "msm"

DOMAIN_MODULES = (
    "agent", "service", "config", "models", "rules", "guards", "prompts", "client", "actions",
    "toolbox", "forms", "extract", "kb", "context", "workflows", "feedback", "llm", "streaming",
    "trace", "frontmatter", "tools", "tools.lookup", "tools.read", "tools.write", "tools.views",
    "tools.insight_tools", "tools.resolution", "tools.registry",
    "insight", "insight.compare", "insight.digest", "insight.export", "insight.stuck",
    "graph", "graph.build", "graph.docs", "graph.nodes", "graph.state",
)


@pytest.mark.parametrize("name", DOMAIN_MODULES)
def test_domain_module_imports(name):
    assert importlib.import_module(f"domain.msm.{name}")


def _imported_modules(path: Path):
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.name
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            yield node.module


@pytest.mark.parametrize("path", sorted(DOMAIN_DIR.rglob("*.py")),
                         ids=lambda p: str(p.relative_to(DOMAIN_DIR)))
def test_domain_does_not_import_the_legacy_package(path):
    bad = [module for module in _imported_modules(path)
           if module == "msm_agent" or module.startswith("msm_agent.")]
    assert bad == [], f"{path.relative_to(DOMAIN_DIR)} imports {bad}"


def test_toolbox_audit_uses_the_configured_log_dir(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from domain.msm import config, toolbox

    monkeypatch.setattr(config, "LOG_DIR", tmp_path)
    action = SimpleNamespace(id="a1", kind="change_status", machine_id="AGENT-T01",
                             summary="đổi trạng thái", steps=[])

    toolbox.audit("admin", action, {"ok": True, "steps": []})

    assert (tmp_path / "audit.jsonl").exists()


def test_domain_actions_use_core_safety_contract():
    from domain.msm.actions import PendingAction, Step

    assert issubclass(PendingAction, CorePendingAction)
    action = PendingAction("change_status", "AGENT-T01", "đổi trạng thái",
                           [Step("MSM_MACHINE_UPDATE_STATUS_001", "update",
                                 {"machineId": "AGENT-T01"}, "lý do")], None)
    assert action.machine_id == "AGENT-T01"
    assert compute_fingerprint(action) == [("MSM_MACHINE_UPDATE_STATUS_001", "update",
                                            {"machineId": "AGENT-T01"})]


def test_domain_guardrail_implements_core_protocol():
    from domain.msm.guards import MsmGuardRail

    guard = MsmGuardRail()
    assert isinstance(guard, GuardRail)
    assert guard.is_action_intent("cho tôi danh sách máy quá hạn") is True


def test_domain_config_reexports_core_values():
    from domain.msm import config as domain_config

    assert domain_config.DATA_DIR == core_config.paths_for("msm").data_dir
    assert domain_config.LOG_DIR == core_config.paths_for("msm").log_dir
    assert domain_config.PORT == core_config.PORT
    assert domain_config.LLM_BASE_URL == core_config.llm_settings("msm").base_url
    assert domain_config.LLM_MODEL == core_config.LLM_MODEL
    assert domain_config.KB_DIR == domain_config.PROJECT / "knowledge" / "msm"
    assert "admin" in domain_config.BYPASS_ADMIN
    assert domain_config.EXPIRING_DAYS == 45
