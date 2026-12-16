import sys
from pathlib import Path
import pytest

APPS = Path(__file__).resolve().parents[2] / "apps" / "msm"
if str(APPS) not in sys.path:
    sys.path.insert(0, str(APPS))

import chainlit_ui
from domain.msm.service import AgentService


def test_next_suggestions_clarify_buttons():
    out = {
        "clarify": [
            {
                "field": "machine_id",
                "asked": "May1",
                "options": ["May10", "May11", "May12"],
            }
        ]
    }
    suggs = chainlit_ui.next_suggestions(out)
    assert suggs == [
        ("May10", "Ý tôi là máy May10"),
        ("May11", "Ý tôi là máy May11"),
        ("May12", "Ý tôi là máy May12"),
    ]


def test_next_suggestions_clarify_with_pending_returns_empty():
    out = {
        "pending": [{"action_id": "a1"}],
        "clarify": [
            {
                "field": "machine_id",
                "asked": "May1",
                "options": ["May10", "May11"],
            }
        ],
    }
    assert chainlit_ui.next_suggestions(out) == []


def test_next_suggestions_falls_back_when_no_clarify():
    out = {
        "tool_calls": [
            {
                "tool": "get_machine_detail",
                "args": {"machine_id": "May11"},
            }
        ]
    }
    suggs = chainlit_ui.next_suggestions(out)
    assert suggs == [
        ("Nhập hiệu chuẩn cho May11", "Nhập hiệu chuẩn cho May11"),
        ("Xem lịch sử May11", "Xem lịch sử May11"),
    ]


def test_service_payload_includes_clarify():
    st = {
        "answer": "Ý bạn là máy May11?",
        "calls": [
            {
                "tool": "get_machine_detail",
                "args": {"machine_id": "may-1"},
                "clarify": {"field": "machine_id", "asked": "may-1", "options": ["May11"]},
            }
        ],
        "pending": {},
        "pending_ids": [],
    }
    payload = AgentService._payload(st)
    assert payload["clarify"] == [
        {"field": "machine_id", "asked": "may-1", "options": ["May11"]}
    ]


def test_form_submit_maps_clarify_to_field_error(monkeypatch):
    svc = AgentService(engine="graph")
    class DummyTB:
        def __init__(self):
            self.turn_loose_ids = {"old"}
            self.turn_clarify_options = {"old"}
            self.pending = {}
            self.inflight = {}
            self.c = None

        def call(self, tool, args):
            return {
                "error": "NOT_FOUND",
                "message": "Không tìm thấy thiết bị May99",
                "clarify": {"field": "machine_id", "asked": "May99", "options": ["May11", "May12"]},
            }

    tb = DummyTB()
    monkeypatch.setattr(svc, "_slot", lambda tid, c: (tb, None))
    monkeypatch.setattr(svc, "_graph", type("DummyGraph", (), {
        "get_state": lambda self, cfg: type("DummyValues", (), {"values": {}})()
    })())

    client = type("DummyClient", (), {"username": "admin"})()
    res = svc._propose_locked(client, "admin:t1", "change_status", {"machine_id": "May99", "status": "Scrap"})
    assert "errors" in res
    assert "machine_id" in res["errors"]
    assert "May11, May12" in res["errors"]["machine_id"]
    assert tb.turn_loose_ids == set()
    assert tb.turn_clarify_options == set()
