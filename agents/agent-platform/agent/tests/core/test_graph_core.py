"""Core graph engine: state channels, streaming, checkpointer and a full turn."""
from __future__ import annotations

import datetime as dt
import json
import threading
from copy import deepcopy

import pytest
from langgraph.checkpoint.sqlite import SqliteSaver

from agent_core.graph import build_agent_graph, init_checkpointer
from agent_core.safety import ActionStep, NoOpGuardRail, PendingAction
from agent_core.state import (Ctx, State, _reads, action_from_dict, action_to_dict,
                              dump_tb, load_tb)
from agent_core.streaming import (Cancelled, StreamContext, cancelled, emit, format_sse,
                                  set_cancel, sse_chunks)
from agent_core.tools import BaseToolbox

PERSISTENT_KEYS = {"history", "entities", "active_set", "active_age", "pending_intent",
                   "uploads", "pending", "inflight", "answers"}
PER_TURN_KEYS = {"input", "text", "linked", "targets", "coref_ask", "used_active",
                 "resolution_ids", "msgs", "tools_mode", "step", "calls", "pending_ids",
                 "answer", "nudge_text", "retried", "result", "message_id", "reads",
                 "workflow", "plan_ran", "plan_calls", "doc_grounded", "has_docs",
                 "fallback"}


class ScriptedLLM:
    def __init__(self, script: list[dict]):
        self.script = deepcopy(script)
        self.calls: list[dict] = []

    def chat(self, messages, tools=None, tool_choice=None):
        self.calls.append({"messages": deepcopy(messages),
                           "tools": [t["function"]["name"] for t in tools or []]})
        assert self.script, "ScriptedLLM ran out of replies"
        return deepcopy(self.script.pop(0))


class DummyToolbox:
    def __init__(self):
        self.pending: dict[str, PendingAction] = {}
        self.inflight: dict[str, PendingAction] = {}
        self.uploads: list[dict] = []
        self.called: list[tuple[str, dict]] = []
        self.confirmed: list[str] = []

    def schemas(self) -> list[dict]:
        return [{"type": "function", "function": {
            "name": "echo", "description": "Echo a value",
            "parameters": {"type": "object", "properties": {"value": {"type": "string"}},
                           "required": ["value"]}}}]

    def call(self, name: str, args: dict):
        self.called.append((name, args))
        if name == "echo":
            return {"ok": True, "value": args.get("value", "")}
        return {"error": "NOT_FOUND", "message": name}

    def confirm(self, action_id: str) -> dict:
        self.pending.pop(action_id, None)
        self.confirmed.append(action_id)
        return {"ok": True, "verification": {"state": "verified"}}

    def reject(self, action_id: str) -> dict:
        self.pending.pop(action_id, None)
        return {"ok": True}


class NudgeGuardRail:
    """Asks for one retry, then lets the turn finish."""

    def __init__(self):
        self.nudges = 0

    def check_turn_guard(self, text: str, state: dict):
        return None

    def should_nudge(self, state: dict):
        if not state.get("retried"):
            self.nudges += 1
            return "Please call a tool before answering."
        return None

    def is_action_intent(self, text: str) -> bool:
        return False


def _action(**over) -> PendingAction:
    fields = {
        "kind": "update",
        "entity_id": "E-1",
        "summary": "Update entity",
        "steps": [ActionStep("API_UPDATE", "update", {"id": "E-1"}, "because")],
        "verify": None,
        "id": "a1",
        "created": dt.datetime.now().isoformat(timespec="seconds"),
    }
    fields.update(over)
    return PendingAction(**fields)


# --------------------------------------------------------------------------- state


def test_state_declares_every_backward_compatible_channel():
    declared = set(State.__annotations__)
    assert PERSISTENT_KEYS <= declared
    assert PER_TURN_KEYS <= declared


def test_reads_reducer_collects_and_clears():
    assert _reads(None, [{"i": 1}]) == [{"i": 1}]
    assert _reads([{"i": 1}], [{"i": 2}]) == [{"i": 1}, {"i": 2}]
    assert _reads([{"i": 1}], None) == []
    assert _reads(None, None) == []


def test_action_roundtrip_keeps_legacy_key(tmp_path):
    action = _action()
    data = action_to_dict(action)
    assert data["entity_id"] == "E-1"
    assert data["action_id"] == "a1"

    restored = action_from_dict(data)
    assert restored.entity_id == "E-1"
    assert restored.id == "a1"
    assert restored.steps[0].api == "API_UPDATE"

    legacy = dict(data)
    legacy.pop("entity_id")
    legacy["machine_id"] = "E-1"          # row written by the old engine
    assert action_from_dict(legacy).entity_id == "E-1"


def test_load_and_dump_toolbox_state(tmp_path):
    upload = tmp_path / "upload.bin"
    upload.write_bytes(b"payload")
    toolbox = DummyToolbox()
    toolbox.pending["a1"] = _action()
    toolbox.inflight["a2"] = _action(id="a2")
    toolbox.uploads = [{"name": "f.bin", "path": str(upload)}]

    dumped = dump_tb(toolbox)
    assert dumped["pending"]["a1"]["action_id"] == "a1"
    assert dumped["uploads"] == [{"name": "f.bin", "path": str(upload)}]

    target = DummyToolbox()
    load_tb(target, dumped)
    assert target.pending["a1"].entity_id == "E-1"
    assert target.inflight["a2"].id == "a2"
    assert target.uploads[0]["data"] == b"payload"


# ------------------------------------------------------------------------ streaming


def test_sse_formatter_and_chunk_generator():
    assert format_sse({"type": "answer", "text": "Xin chào"}) == (
        'data: {"type": "answer", "text": "Xin chào"}\n\n')
    assert list(sse_chunks([{"a": 1}, {"b": 2}])) == [
        'data: {"a": 1}\n\n', 'data: {"b": 2}\n\n']


def test_stream_context_binds_and_checks_cancellation():
    event = threading.Event()
    context = StreamContext(cancel=event, labels={"echo": "Echoing"})
    with context:
        assert cancelled() is False
        assert context.label("echo") == "Echoing"
        event.set()
        assert context.cancelled() is True
        with pytest.raises(Cancelled):
            context.emit({"type": "tool_start", "tool": "echo"})
    assert cancelled() is False


def test_emit_is_a_noop_outside_a_graph():
    set_cancel(None)
    emit({"type": "answer", "text": "plain"})


# --------------------------------------------------------------------- checkpointer


def test_init_checkpointer_creates_sqlite_file(tmp_path):
    path = tmp_path / "nested" / "threads.sqlite"
    saver = init_checkpointer(path)
    assert isinstance(saver, SqliteSaver)
    assert path.is_file()


# ------------------------------------------------------------------------ turn flow


def test_simple_turn_dispatches_a_tool_and_finalises():
    toolbox = DummyToolbox()
    llm = ScriptedLLM([
        {"role": "assistant", "content": "", "tool_calls": [{
            "id": "c1", "type": "function",
            "function": {"name": "echo", "arguments": json.dumps({"value": "hi"})}}]},
        {"role": "assistant", "content": "done"},
    ])
    graph = build_agent_graph(toolbox, NoOpGuardRail())

    out = graph.invoke({"input": {"type": "ask", "text": "say hi"}},
                       context=Ctx(toolbox, llm))

    assert out["answer"] == "done"
    assert toolbox.called == [("echo", {"value": "hi"})]
    assert out["step"] == 1
    assert out["calls"][0]["tool"] == "echo"
    assert out["message_id"]
    assert out["history"][-2:] == [{"role": "user", "content": "say hi"},
                                   {"role": "assistant", "content": "done"}]
    assert llm.calls[0]["tools"] == ["echo"]


def test_guardrail_can_request_one_retry():
    toolbox = DummyToolbox()
    llm = ScriptedLLM([
        {"role": "assistant", "content": "answer without tools"},
        {"role": "assistant", "content": "done after nudge"},
    ])
    guardrail = NudgeGuardRail()
    graph = build_agent_graph(toolbox, guardrail)

    out = graph.invoke({"input": {"type": "ask", "text": "do it"}},
                       context=Ctx(toolbox, llm))

    assert out["retried"] is True
    assert out["answer"] == "done after nudge"
    assert guardrail.nudges == 1
    assert len(llm.calls) == 2
    assert llm.calls[1]["messages"][-1]["content"] == "Please call a tool before answering."


def test_clarification_short_circuits_the_llm():
    toolbox = DummyToolbox()
    llm = ScriptedLLM([])
    graph = build_agent_graph(toolbox, NoOpGuardRail())

    out = graph.invoke({"input": {"type": "ask", "text": "which one?", "clarify": "Which entity?"}},
                       context=Ctx(toolbox, llm))

    assert out["answer"] == "Which entity?"
    assert out["msgs"] == []
    assert llm.calls == []


def test_confirm_moves_pending_to_inflight_then_executes():
    toolbox = DummyToolbox()
    llm = ScriptedLLM([])
    graph = build_agent_graph(toolbox, NoOpGuardRail())

    # The checkpointed state is the source of truth for pending cards.
    out = graph.invoke({"input": {"type": "confirm", "action_id": "a1"},
                        "pending": {"a1": action_to_dict(_action())}},
                       context=Ctx(toolbox, llm))

    assert out["result"]["ok"] is True
    assert toolbox.confirmed == ["a1"]
    assert toolbox.pending == {}
    assert toolbox.inflight == {}
    assert out["answer"] == "Done."
    assert out["history"][-2:] == [{"role": "user", "content": "confirm a1"},
                                   {"role": "assistant", "content": "Done."}]


def test_cancel_removes_the_pending_card_without_executing():
    toolbox = DummyToolbox()
    graph = build_agent_graph(toolbox, NoOpGuardRail())

    out = graph.invoke({"input": {"type": "cancel", "action_id": "a1"},
                        "pending": {"a1": action_to_dict(_action())}},
                       context=Ctx(toolbox, ScriptedLLM([])))

    assert out["result"] == {"ok": True}
    assert toolbox.pending == {}
    assert toolbox.confirmed == []


def test_expired_card_is_rejected():
    toolbox = DummyToolbox()
    graph = build_agent_graph(toolbox, NoOpGuardRail())
    expired = _action(created="2000-01-01T00:00:00")

    out = graph.invoke({"input": {"type": "confirm", "action_id": "a1"},
                        "pending": {"a1": action_to_dict(expired)}},
                       context=Ctx(toolbox, ScriptedLLM([])))

    assert out["result"]["error"] == "EXPIRED"
    assert toolbox.pending == {}
    assert toolbox.confirmed == []


def test_unknown_action_is_ignored():
    toolbox = DummyToolbox()
    graph = build_agent_graph(toolbox, NoOpGuardRail())

    out = graph.invoke({"input": {"type": "confirm", "action_id": "missing"}},
                       context=Ctx(toolbox, ScriptedLLM([])))

    assert out["result"] is None
    assert toolbox.confirmed == []


def test_checkpointer_restores_history_between_turns(tmp_path):
    path = tmp_path / "threads.sqlite"
    saver = init_checkpointer(path)
    toolbox = DummyToolbox()
    llm = ScriptedLLM([{"role": "assistant", "content": "first"},
                       {"role": "assistant", "content": "second"}])
    graph = build_agent_graph(toolbox, NoOpGuardRail(), checkpointer=saver)
    config = {"configurable": {"thread_id": "t1"}}

    graph.invoke({"input": {"type": "ask", "text": "one"}}, config=config,
                 context=Ctx(toolbox, llm))
    out = graph.invoke({"input": {"type": "ask", "text": "two"}}, config=config,
                       context=Ctx(toolbox, llm))

    assert out["answer"] == "second"
    assert [m["content"] for m in out["history"]] == ["one", "first", "two", "second"]

    # A fresh checkpointer on the same file sees the persisted thread.
    restored = init_checkpointer(path)
    graph2 = build_agent_graph(DummyToolbox(), NoOpGuardRail(), checkpointer=restored)
    state = graph2.get_state(config).values
    assert [m["content"] for m in state["history"]] == ["one", "first", "two", "second"]


def test_dummy_toolbox_satisfies_the_core_protocol():
    assert isinstance(DummyToolbox(), BaseToolbox)
