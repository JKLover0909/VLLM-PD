"""Tests for agent_core.domain_contract and per-domain bundles."""
import importlib
from inspect import isfunction, isclass
from pathlib import Path
from typing import Callable

import pytest

from agent_core.config import DomainPaths
from agent_core.domain_contract import DomainBundle


DOMAIN_ROOT = Path(__file__).resolve().parents[2] / "domain"
DISCOVERED_DOMAINS = sorted(
    p.name for p in DOMAIN_ROOT.iterdir() if p.is_dir() and (p / "__init__.py").exists()
)


class FakeChat:
    def chat(self, messages, tools=None, tool_choice=None):
        return {"role": "assistant", "content": "fake response"}


class FakeKB:
    def search(self, query: str, top_k: int = 3):
        return []


def test_domains_discovered():
    assert len(DISCOVERED_DOMAINS) >= 2
    assert "msm" in DISCOVERED_DOMAINS
    assert "abnormal" in DISCOVERED_DOMAINS


@pytest.mark.parametrize("domain_id", DISCOVERED_DOMAINS)
def test_domain_bundle_contract(domain_id: str):
    mod = importlib.import_module(f"domain.{domain_id}.bundle")
    assert hasattr(mod, "bundle"), f"domain.{domain_id}.bundle must export 'bundle'"
    b = getattr(mod, "bundle")
    assert type(b).__name__ == "DomainBundle"
    assert b.domain_id == domain_id
    assert type(b.paths).__name__ == "DomainPaths"
    assert hasattr(b.paths, "data_dir")
    assert hasattr(b.paths, "log_dir")
    assert hasattr(b.paths, "agent_db")
    assert hasattr(b.paths, "embedding_cache_dir")
    assert hasattr(b.paths, "kb_dir")
    assert callable(b.llm_factory)
    assert callable(b.service_factory)
    assert b.kb is None or hasattr(b.kb, "search") or callable(b.kb)


def test_bundle_service_accepts_fakes():
    # MSM bundle accepts fake llm_factory and fake kb
    msm_mod = importlib.import_module("domain.msm.bundle")
    msm_bundle = msm_mod.bundle
    msm_svc = msm_bundle.service_factory(kb=None, llm_factory=lambda: FakeChat())
    assert hasattr(msm_svc, "ask")

    # Abnormal bundle accepts fake llm and fake kb
    abnormal_mod = importlib.import_module("domain.abnormal.bundle")
    abnormal_bundle = abnormal_mod.bundle
    abnormal_svc = abnormal_bundle.service_factory(kb=FakeKB(), llm=FakeChat())
    assert hasattr(abnormal_svc, "ask")
