"""C10: the web select catalog (manageSelectByElement) must not drift from fields.py.

Contract from the real frontend (reg.js:583, :4001): GET .../manageSelectByElement returns
an object with a ``SELECT`` map: ``{select_key: {value: label}}``.
"""
import os
import warnings

import pytest

from domain.fivem1e import fields
from domain.fivem1e.client import Fivem1eClient, parse_select_catalog
from fivem1e_fakes import FakeSelectSession


def _payload() -> dict:
    return {
        "code": 200,
        "data": {
            "SELECT": {
                "01_015_select": dict(fields.DEPARTMENTS),
                "01_004_select": dict(fields.CHANGE_TYPES),
            }
        },
    }


def test_select_catalog_parses_and_caches():
    session = FakeSelectSession(_payload())
    client = Fivem1eClient(api_url="http://fivem1e.test", session=session, token="tok")
    catalog = client.select_catalog()
    assert catalog["01_015_select"] == fields.DEPARTMENTS
    assert catalog["01_004_select"] == fields.CHANGE_TYPES
    assert session.get_calls == 1
    client.select_catalog()
    assert session.get_calls == 1


def test_parse_accepts_select_at_top_level():
    assert parse_select_catalog({"code": 200, "SELECT": {"01_015_select": {"B01": "Khoan"}}}) == {
        "01_015_select": {"B01": "Khoan"}
    }


def test_live_fields_match_web_select_catalog():
    """RUN_LIVE=1 only: code-set drift fails, label drift warns (C10 "warn when fields.py drifts")."""
    if os.getenv("RUN_LIVE") != "1":
        pytest.skip("RUN_LIVE=1 only")
    client = Fivem1eClient(token=os.getenv("FIVEM1E_TOKEN", ""))
    catalog = client.select_catalog()
    for key, table in (
        ("01_015_select", fields.DEPARTMENTS),
        ("01_004_select", fields.CHANGE_TYPES),
    ):
        live = catalog.get(key) or {}
        assert set(live) == set(table), f"{key} code set drifted from fields.py"
        drifted = {code: (live[code], table[code]) for code in live if live[code] != table[code]}
        if drifted:
            warnings.warn(f"{key} label drift vs fields.py: {drifted}")
