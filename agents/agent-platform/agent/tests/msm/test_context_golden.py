"""Golden prompt test for MSM context building (feature 023, stream S1).

Recorded on main at 95f754e BEFORE the `_build_ctx` refactor. The refactor is
behaviour-preserving, so this test must pass unchanged before and after it.
"""
from __future__ import annotations

from agent_core import config
from domain.msm import config as msm_config
from domain.msm.service import AgentService
from conftest import _tables
from fakes import FakeClient, FakeLLM

A, B, C, D = ("A" * 5000, "B" * 5000, "C" * 5000, "D" * 5000)
SUMMARY_SYS = "Tóm tắt các lượt sau thành ghi chú sự kiện: máy nào, việc gì, kết quả, việc còn treo"
MAIN = "<MAIN_SYSTEM>"
ROW_KEYS = ["content", "id", "message_id", "role", "steps", "ts"]
NEW_KEYS = ["content", "role"]
READ_TOOLS = ["search_machines", "search_docs"]
SUMMARY_KW = {"max_tokens": 700, "gate_timeout_s": 1.0}


def _answer(content: str) -> dict:
    return {"content": content, "tool_calls": []}


def _normalise(call: dict) -> dict:
    msgs = []
    for i, m in enumerate(call["messages"]):
        content = str(m.get("content") or "")
        if i == 0 and m.get("role") == "system" and content.startswith("Bạn là MSM Agent"):
            content = MAIN          # main system prompt holds today's date
        msgs.append((m.get("role"), content, sorted(m.keys())))
    extra = {k: v for k, v in call.items() if k not in ("messages", "tools")}
    return {"tools": call["tools"], "kwargs": extra, "messages": msgs}


EXPECTED = [
    {"tools": READ_TOOLS, "kwargs": {}, "messages": [
        ("system", MAIN, NEW_KEYS), ("user", "Q1", NEW_KEYS)]},
    {"tools": READ_TOOLS, "kwargs": {}, "messages": [
        ("system", MAIN, NEW_KEYS), ("user", "Q1", ROW_KEYS), ("assistant", A, ROW_KEYS),
        ("user", "Q2", NEW_KEYS)]},
    {"tools": [], "kwargs": SUMMARY_KW, "messages": [
        ("system", SUMMARY_SYS, NEW_KEYS), ("user", "Q1", NEW_KEYS), ("assistant", A, NEW_KEYS)]},
    {"tools": READ_TOOLS, "kwargs": {}, "messages": [
        ("system", MAIN, NEW_KEYS),
        ("user", "[Tóm tắt hội thoại trước đó]\nS1", NEW_KEYS), ("assistant", "Đã ghi nhận.", NEW_KEYS),
        ("user", "Q2", ROW_KEYS), ("assistant", B, ROW_KEYS), ("user", "Q3", NEW_KEYS)]},
    {"tools": [], "kwargs": SUMMARY_KW, "messages": [
        ("system", SUMMARY_SYS, NEW_KEYS), ("user", "[Tóm tắt trước đó]\nS1\n\nQ2", NEW_KEYS),
        ("assistant", B, NEW_KEYS)]},
    {"tools": READ_TOOLS, "kwargs": {}, "messages": [
        ("system", MAIN, NEW_KEYS),
        ("user", "[Tóm tắt hội thoại trước đó]\nS2", NEW_KEYS), ("assistant", "Đã ghi nhận.", NEW_KEYS),
        ("user", "Q3", ROW_KEYS), ("assistant", C, ROW_KEYS), ("user", "Q4", NEW_KEYS)]},
]


def _run(tmp_path, monkeypatch):
    for mod in (config, msm_config):
        monkeypatch.setattr(mod, "AGENT_CONTEXT_BUDGET_TOKENS", 12000)
        monkeypatch.setattr(mod, "AGENT_CONTEXT_RESERVE_TOKENS", 8000)
        monkeypatch.setattr(mod, "AGENT_CONTEXT_SUMMARY_MIN_DROP_TOKENS", 50)
    captured: list[FakeLLM] = []

    def make():
        llm = FakeLLM([_answer(A), _answer(B), _answer("S1"), _answer(C), _answer("S2"), _answer(D)])
        captured.append(llm)
        return llm

    svc = AgentService(engine="graph", db_path=tmp_path / "threads.sqlite", kb=object(), llm_factory=make)
    thread_id = svc.create_thread("admin", "Golden")
    client = FakeClient(_tables())
    for q in ("Q1", "Q2", "Q3", "Q4"):
        svc.ask(client, thread_id, q)
    return svc, thread_id, captured[0]


def test_build_ctx_prompts_match_golden(tmp_path, monkeypatch):
    svc, thread_id, llm = _run(tmp_path, monkeypatch)

    assert [_normalise(c) for c in llm.calls] == EXPECTED
    row = svc._index.execute(
        "SELECT summary, summary_upto_id FROM threads_index WHERE thread_id=?", (thread_id,)).fetchone()
    assert row["summary"] == "S2"
    assert row["summary_upto_id"] == 4


def test_build_ctx_delegates_to_core_summarize(tmp_path, monkeypatch):
    import domain.msm.service as service_mod
    from agent_core import context_builder

    seen: list[dict] = []

    def spy(*args, **kwargs):
        seen.append(kwargs)
        return context_builder.summarize(*args, **kwargs)

    monkeypatch.setattr(service_mod, "summarize", spy, raising=False)
    svc, thread_id, llm = _run(tmp_path, monkeypatch)

    assert [_normalise(c) for c in llm.calls] == EXPECTED
    assert len(seen) >= 2
    assert seen[0]["system_prompt"] == SUMMARY_SYS
    assert seen[0]["budget_tokens"] == 4000          # history_budget(12000, 8000)
    assert seen[0]["min_drop_tokens"] == 50
