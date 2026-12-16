import ast
from dataclasses import fields
from pathlib import Path

import pytest

import agent_core.config as config

ENV_VARS = (
    "AGENT_DATA_DIR", "AGENT_LOG_DIR", "AGENT_DB", "EMBEDDING_CACHE_DIR",
    "MSM_LLM_BASE_URL", "MSM_LLM_SLOTS", "ABNORMAL_LLM_BASE_URL", "ABNORMAL_LLM_SLOTS",
)


@pytest.fixture
def clean_env(monkeypatch):
    for name in ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def _assert_all_fields_differ():
    msm, abn = config.paths_for("msm"), config.paths_for("abnormal")
    for f in fields(config.DomainPaths):
        assert getattr(msm, f.name) != getattr(abn, f.name), f.name


def test_paths_disjoint(clean_env):
    _assert_all_fields_differ()
    assert config.paths_for("msm").data_dir == config.ROOT / "data" / "msm"


def test_kb_dir_namespaced(clean_env):
    for d in ("msm", "abnormal"):
        assert config.paths_for(d).kb_dir == config.ROOT.parent / "knowledge" / d


def test_override_is_namespaced(clean_env, tmp_path):
    clean_env.setenv("AGENT_DATA_DIR", str(tmp_path / "d"))
    clean_env.setenv("AGENT_LOG_DIR", str(tmp_path / "l"))
    clean_env.setenv("EMBEDDING_CACHE_DIR", str(tmp_path / "c"))
    msm, abn = config.paths_for("msm"), config.paths_for("abnormal")
    assert msm.data_dir == tmp_path / "d" / "msm"
    assert abn.data_dir == tmp_path / "d" / "abnormal"
    assert msm.log_dir == tmp_path / "l" / "msm"
    assert msm.embedding_cache_dir == tmp_path / "c" / "msm"
    assert msm.agent_db == tmp_path / "d" / "msm" / "threads.sqlite"
    _assert_all_fields_differ()


def test_agent_db_override_is_namespaced(clean_env, tmp_path):
    clean_env.setenv("AGENT_DB", str(tmp_path / "x.sqlite"))
    assert config.paths_for("msm").agent_db == tmp_path / "msm" / "x.sqlite"
    assert config.paths_for("abnormal").agent_db == tmp_path / "abnormal" / "x.sqlite"


def test_llm_settings_fallback(clean_env):
    assert config.llm_settings("msm") == config.LLMSettings(config.LLM_BASE_URL, config.LLM_SLOTS)


def test_llm_settings_domain_wins(clean_env):
    clean_env.setenv("ABNORMAL_LLM_BASE_URL", "http://x/v1")
    clean_env.setenv("ABNORMAL_LLM_SLOTS", "2")
    got = config.llm_settings("abnormal")
    assert got == config.LLMSettings("http://x/v1", 2)
    assert isinstance(got.slots, int)
    assert config.llm_settings("msm") == config.LLMSettings(config.LLM_BASE_URL, config.LLM_SLOTS)


def test_no_domain_uses_core_feedback_or_audit(clean_env):
    agent = config.ROOT
    roots = [agent / "domain", agent / "apps"]
    bad = []
    for root in roots:
        if not root.exists():
            continue
        for path in root.rglob("*.py"):
            if "__pycache__" in path.parts:
                continue
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    if any(a.name in ("agent_core.feedback", "agent_core.audit.logger") for a in node.names):
                        bad.append(str(path))
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    if mod in ("agent_core.feedback", "agent_core.audit.logger"):
                        bad.append(str(path))
                    elif mod == "agent_core.audit" and any(a.name in ("audit", "audit_safe") for a in node.names):
                        bad.append(str(path))
    assert not bad, bad
