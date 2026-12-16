"""Domain conformance: every domain discovered under ``agent/domain`` must expose the S4 contract.

This suite does not exercise service busy-mapping or streaming behaviour; per-domain unit
tests own those. It only pins the structural contract plus storage/LLM isolation.
"""
from __future__ import annotations

import ast
import importlib
import os
from pathlib import Path

import pytest

import agent_core.llm as core_llm
from agent_core.config import DomainPaths, llm_settings, paths_for
from agent_core.domain_contract import DomainBundle

from conftest import AGENT_ROOT, DOMAINS

DOMAIN_ROOT = AGENT_ROOT / "domain"


def _bundle(domain_id: str) -> DomainBundle:
    if not (DOMAIN_ROOT / domain_id / "bundle.py").is_file():
        pytest.fail(f"{domain_id} missing bundle.py")
    try:
        module = importlib.import_module(f"domain.{domain_id}.bundle")
    except ImportError as exc:  # a broken bundle must name the domain, not silently skip
        pytest.fail(f"{domain_id} bundle import failed: {exc}")
    bundle = getattr(module, "bundle", None)
    assert isinstance(bundle, DomainBundle), f"domain.{domain_id}.bundle must export a DomainBundle"
    return bundle


def test_bundle_declares_contract(domain_id):
    bundle = _bundle(domain_id)
    assert bundle.domain_id == domain_id
    assert isinstance(bundle.paths, DomainPaths)
    for attr in ("data_dir", "log_dir", "agent_db", "embedding_cache_dir", "kb_dir"):
        assert isinstance(getattr(bundle.paths, attr), Path), f"paths.{attr} must be a Path"
    assert callable(bundle.llm_factory)
    assert callable(bundle.service_factory)
    assert bundle.kb is None or hasattr(bundle.kb, "search") or callable(bundle.kb)


def test_paths_are_isolated(domain_id):
    bundle = _bundle(domain_id)
    expected = paths_for(domain_id)
    assert bundle.paths == expected
    data_dir = Path(bundle.paths.data_dir).resolve()
    if os.getenv("AGENT_DATA_DIR"):
        assert data_dir.name == domain_id
    else:
        assert data_dir == (AGENT_ROOT / "data" / domain_id).resolve()
    if not os.getenv("AGENT_DB"):
        assert bundle.paths.agent_db.parent == bundle.paths.data_dir
    assert Path(bundle.paths.kb_dir).name == domain_id
    for other in DOMAINS:
        if other == domain_id:
            continue
        other_dir = paths_for(other).data_dir.resolve()
        assert data_dir != other_dir, f"{domain_id} shares data_dir with {other}"
        assert other_dir not in data_dir.parents, f"{domain_id} data_dir nests under {other}"


def test_llm_factory_is_usable(domain_id):
    bundle = _bundle(domain_id)
    llm = bundle.llm_factory()
    assert llm is not None
    assert callable(llm) or hasattr(llm, "chat"), "llm_factory must return a callable or chat client"


def test_llm_gate_uses_domain_key(domain_id):
    bundle = _bundle(domain_id)
    settings = llm_settings(domain_id)
    key = settings.base_url.rstrip("/")
    gate = core_llm.gate_for(settings.base_url, settings.slots)
    assert core_llm._GATES[key] is gate
    # Eager domains register at import; lazy domains register on first call — both must share the key.
    module = importlib.import_module(bundle.llm_factory.__module__)
    eager_gate = getattr(module, "LLM_GATE", None)
    if eager_gate is not None:
        assert eager_gate is gate
    llm = bundle.llm_factory()
    base_url = getattr(llm, "base_url", None)
    if base_url is not None:
        assert base_url.rstrip("/") == key


def _agent_domain_aliases(path: Path) -> list[str]:
    """R13: ``from agent.domain import <other>`` escapes prefix checks — collect those aliases."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    names: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module == "agent.domain":
            names.extend(alias.name for alias in node.names)
    return names


def test_no_cross_domain_package_imports(domain_id):
    roots = (DOMAIN_ROOT / domain_id, AGENT_ROOT / "apps" / domain_id, AGENT_ROOT / f"{domain_id}_agent")
    for root in roots:
        if not root.is_dir():
            continue
        for path in root.rglob("*.py"):
            for name in _agent_domain_aliases(path):
                if name in DOMAINS and name != domain_id:
                    pytest.fail(f"{path.relative_to(AGENT_ROOT)} imports agent.domain.{name}")
