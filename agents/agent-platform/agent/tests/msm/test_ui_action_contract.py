"""ui_action contract (017 stream A): optional field next to nav, this-turn only, ui_action beats nav."""
import json

import pytest

from conftest import _tables
from fakes import FakeClient, FakeLLM
from domain.msm import config
from domain.msm import agent as agent_mod
from domain.msm.graph import nodes
from domain.msm.service import AgentService
from domain.msm.tools import registry, selection

UI = {"type": "history", "op": "reload"}
NAV = {"url": "/app/msm-machine/msm-machine-list", "title": "Danh sách thiết bị", "target": "machine_list"}


def _answer(content):
    return {"content": content, "tool_calls": []}


def _tool(cid, name, **args):
    return {"content": "", "tool_calls": [{"id": cid, "type": "function",
            "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}}]}


@pytest.fixture(autouse=True)
def _data_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")


@pytest.fixture(autouse=True)
def _audit(monkeypatch):
    from domain.msm import toolbox
    monkeypatch.setattr(toolbox, "audit", lambda *a, **k: None)


def _factory(script):
    return lambda: FakeLLM(script)


def _service(tmp_path, script, engine="graph"):
    return AgentService(engine=engine, db_path=tmp_path / "threads.sqlite",
                        kb=object(), llm_factory=_factory(script))


def _probe(monkeypatch, out):
    """Register a throwaway read tool returning `out`; ORDER and retriever rebuilt so schemas() accepts it."""
    name = "_ui_action_probe"
    monkeypatch.setattr(registry, "REGISTRY", dict(registry.REGISTRY))
    registry.tool(name, "throwaway ui_action probe", {})(lambda tb, **args: out)
    monkeypatch.setattr(registry, "ORDER", registry.ORDER + (name,))
    monkeypatch.setattr(selection, "_RETRIEVER", None)
    return name


def test_ui_action_in_chat_response_when_tool_returns_it(tmp_path, monkeypatch):
    probe = _probe(monkeypatch, {"ui_action": dict(UI), "message": "x"})
    svc = _service(tmp_path, [_tool("u1", probe), _answer("Đang tải lại trang…")])
    out = svc.ask(FakeClient(_tables(), username="admin"), "admin:a", "tải lại trang")
    assert out["ui_action"] == UI


def test_ui_action_none_when_unused(tmp_path):
    svc = _service(tmp_path, [_answer("Xin chào.")])
    out = svc.ask(FakeClient(_tables(), username="admin"), "admin:a", "xin chào")
    assert out["ui_action"] is None
    assert set(out) >= {"answer", "tool_calls", "pending_ids", "pending", "message_id",
                        "views", "forms", "clarify", "nav", "pills", "steps"}
    assert out["nav"] is None


def test_ui_action_not_carried_to_next_turn(tmp_path, monkeypatch):
    probe = _probe(monkeypatch, {"ui_action": dict(UI), "message": "x"})
    svc = _service(tmp_path, [_tool("u1", probe), _answer("Đang tải lại trang…"),
                              _answer("Không có gì.")])
    client = FakeClient(_tables(), username="admin")
    first = svc.ask(client, "admin:a", "tải lại trang")
    assert first["ui_action"] == UI
    second = svc.ask(client, "admin:a", "cảm ơn")
    assert second["ui_action"] is None


def test_ui_action_wins_over_nav(tmp_path, monkeypatch):
    probe = _probe(monkeypatch, {"ui_action": dict(UI), "nav": dict(NAV), "message": "x"})
    svc = _service(tmp_path, [_tool("u1", probe), _answer("Đang tải lại trang…")])
    out = svc.ask(FakeClient(_tables(), username="admin"), "admin:a", "tải lại trang")
    assert out["ui_action"] == UI
    assert out["nav"] is None


def test_call_record_copies_ui_action():
    out = {"ui_action": dict(UI), "message": "x"}
    assert nodes._call_record("t", {}, out)["ui_action"] == UI
    assert agent_mod._call_record("t", {}, out)["ui_action"] == UI
    assert "ui_action" not in nodes._call_record("t", {}, {"message": "x"})


def test_legacy_engine_has_no_ui_action(tmp_path, monkeypatch):
    probe = _probe(monkeypatch, {"ui_action": dict(UI), "message": "x"})
    svc = _service(tmp_path, [_tool("u1", probe), _answer("Đang tải lại trang…")], engine="legacy")
    out = svc.ask(FakeClient(_tables(), username="admin"), "admin:a", "tải lại trang")
    assert out.get("ui_action") is None
    assert "nav" not in out or out["nav"] is None
    assert out["answer"]  # legacy engine answers as plain text, no widget action
