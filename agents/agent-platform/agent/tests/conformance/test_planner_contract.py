"""Every domain bundle declares a valid PlannerSpec.

MSM is the only domain with write kinds; abnormal, fivem1e and demo are
declaration-only adopters: no write vocabulary and a gate that never fires.
"""
from __future__ import annotations

from importlib import import_module

import pytest

from agent_core.domain_contract import DomainBundle
from agent_core.planning.spec import PlannerSpec

DOMAINS = ("msm", "abnormal", "fivem1e", "demo", "mms")
READ_ONLY_DOMAINS = ("abnormal", "fivem1e", "demo", "mms")
WRITE_LIKE_TEXT = "ghi nhận kết quả và cập nhật thông tin máy"


def _bundle(domain: str) -> DomainBundle:
    return import_module(f"domain.{domain}.bundle").bundle


@pytest.mark.parametrize("domain", DOMAINS)
def test_every_bundle_planner_is_valid(domain):
    bundle = _bundle(domain)

    assert isinstance(bundle, DomainBundle)
    assert isinstance(bundle.planner, PlannerSpec)


@pytest.mark.parametrize("domain", READ_ONLY_DOMAINS)
def test_declaration_only_bundle_has_empty_planner(domain):
    planner = _bundle(domain).planner

    assert planner.write_kinds == frozenset()
    assert planner.gate(WRITE_LIKE_TEXT) is False


def test_msm_planner_declares_write_kinds():
    from domain.msm.bundle import bundle

    assert bundle.planner.write_kinds
