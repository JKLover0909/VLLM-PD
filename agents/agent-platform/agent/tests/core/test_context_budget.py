"""Tests for context budget estimation, selection, and config clamping."""
import importlib
from pathlib import Path

import pytest

import agent_core.config as config
from agent_core.audit.trace import TRACE
from agent_core.context_budget import (CHARS_PER_TOKEN, SAFETY,
                                       estimate_tokens, select_context)


def _msg(role: str, content: str, msg_id: int) -> dict:
    return {"id": msg_id, "role": role, "content": content}


def test_empty_input():
    assert estimate_tokens("") == 0
    kept, dropped = select_context([], 10000)
    assert kept == []
    assert dropped == []


def test_selects_whole_turns_only():
    # 250 chars / 2.5 = 100 tokens; 500 chars / 2.5 = 200 tokens
    # Turn 1: 300 tokens; Turn 2: 300 tokens
    t1_user = _msg("user", "u" * 250, 1)
    t1_asst = _msg("assistant", "a" * 500, 2)
    t2_user = _msg("user", "u" * 250, 3)
    t2_asst = _msg("assistant", "a" * 500, 4)
    messages = [t1_user, t1_asst, t2_user, t2_asst]

    # Budget 500 * 0.9 = 450 tokens -> fits Turn 2 (300) but not Turn 1 + 2 (600)
    kept, dropped = select_context(messages, budget_tokens=500)
    assert kept == [t2_user, t2_asst]
    assert dropped == [t1_user, t1_asst]


def test_starts_on_user_row():
    t1_user = _msg("user", "u" * 250, 1)
    t1_asst = _msg("assistant", "a" * 500, 2)
    t2_user = _msg("user", "u" * 250, 3)
    t2_asst = _msg("assistant", "a" * 500, 4)
    messages = [t1_user, t1_asst, t2_user, t2_asst]

    kept, dropped = select_context(messages, budget_tokens=500)
    assert len(kept) > 0
    assert kept[0]["role"] == "user"


def test_respects_budget_and_safety_margin():
    # Safety factor = 0.90
    assert SAFETY == 0.90
    assert CHARS_PER_TOKEN == 2.5

    # 3 turns, each 100 tokens (user 125 chars=50 tok, asst 125 chars=50 tok)
    t1 = [_msg("user", "1" * 125, 1), _msg("assistant", "1" * 125, 2)]
    t2 = [_msg("user", "2" * 125, 3), _msg("assistant", "2" * 125, 4)]
    t3 = [_msg("user", "3" * 125, 5), _msg("assistant", "3" * 125, 6)]
    messages = t1 + t2 + t3

    # Budget 300 * 0.90 = 270 tokens -> can fit 2 turns (200 tokens), cannot fit 3 (300 tokens)
    kept, dropped = select_context(messages, budget_tokens=300)
    assert kept == t2 + t3
    assert dropped == t1


def test_summary_counts_against_budget_and_is_not_in_kept():
    t1 = [_msg("user", "1" * 125, 1), _msg("assistant", "1" * 125, 2)]  # 100 tokens
    t2 = [_msg("user", "2" * 125, 3), _msg("assistant", "2" * 125, 4)]  # 100 tokens
    messages = t1 + t2

    # Budget 250 * 0.90 = 225 tokens. Without summary, both turns fit (200 <= 225).
    # Summary of 250 chars = 100 tokens -> remaining budget 225 - 100 = 125 tokens.
    # Only t2 (100 tokens) fits.
    summary = {"role": "system", "content": "s" * 250}
    kept, dropped = select_context(messages, budget_tokens=250, summary=summary)

    assert kept == t2
    assert dropped == t1
    assert summary not in kept


def test_single_turn_larger_than_budget_is_kept_and_logged(caplog):
    # Single turn of 500 tokens (1250 chars)
    t1 = [_msg("user", "u" * 125, 1), _msg("assistant", "a" * 125, 2)]  # 100 tokens
    t2 = [_msg("user", "u" * 625, 3), _msg("assistant", "a" * 625, 4)]  # 500 tokens
    messages = t1 + t2

    n_trace = len(TRACE)
    # Budget 200 * 0.90 = 180 tokens. t2 alone is 500 tokens > 180 tokens.
    kept, dropped = select_context(messages, budget_tokens=200)

    # Must keep newest turn alone
    assert kept == t2
    assert dropped == t1

    # Must log context.over_budget
    over_budget_events = [e for e in TRACE[n_trace:] if e.get("event") == "context.over_budget"]
    assert len(over_budget_events) >= 1 or "context.over_budget" in caplog.text


def test_trailing_user_row_is_a_turn():
    t1 = [_msg("user", "u" * 125, 1), _msg("assistant", "a" * 125, 2)]  # 100 tokens
    t2_trailing = [_msg("user", "u" * 125, 3)]  # 50 tokens
    messages = t1 + t2_trailing

    # Budget 100 * 0.90 = 90 tokens -> t2 fits (50 <= 90), t1 does not fit with t2 (150 > 90)
    kept, dropped = select_context(messages, budget_tokens=100)
    assert kept == t2_trailing
    assert dropped == t1


def test_orphan_leading_assistant_rows_are_dropped():
    orphan1 = _msg("assistant", "hello orphan", 1)
    orphan2 = _msg("assistant", "second orphan", 2)
    t1 = [_msg("user", "u" * 125, 3), _msg("assistant", "a" * 125, 4)]
    messages = [orphan1, orphan2] + t1

    kept, dropped = select_context(messages, budget_tokens=500)
    assert kept == t1
    assert dropped == [orphan1, orphan2]

    # Only orphan rows -> kept is empty, all dropped
    kept_only_orphan, dropped_only_orphan = select_context([orphan1, orphan2], budget_tokens=500)
    assert kept_only_orphan == []
    assert dropped_only_orphan == [orphan1, orphan2]


def test_config_clamps(monkeypatch):
    # Test budget below 12000 clamped to 12000
    monkeypatch.setenv("AGENT_CONTEXT_BUDGET_TOKENS", "5000")
    monkeypatch.setenv("AGENT_CONTEXT_RESERVE_TOKENS", "8000")
    reloaded = importlib.reload(config)
    assert reloaded.AGENT_CONTEXT_BUDGET_TOKENS == 12000

    # Test budget above 35000 clamped to 35000
    monkeypatch.setenv("AGENT_CONTEXT_BUDGET_TOKENS", "50000")
    reloaded = importlib.reload(config)
    assert reloaded.AGENT_CONTEXT_BUDGET_TOKENS == 35000

    # Test history budget never below 4000
    # If budget=12000 and reserve=10000, reserve clamped to 8000 -> history budget 4000
    monkeypatch.setenv("AGENT_CONTEXT_BUDGET_TOKENS", "12000")
    monkeypatch.setenv("AGENT_CONTEXT_RESERVE_TOKENS", "11000")
    reloaded = importlib.reload(config)
    assert reloaded.AGENT_CONTEXT_RESERVE_TOKENS <= 8000
    assert reloaded.AGENT_CONTEXT_HISTORY_BUDGET_TOKENS >= 4000
    assert reloaded.history_budget(12000, 11000) >= 4000

    # Clean up
    monkeypatch.undo()
    importlib.reload(config)


def test_ctx_defaults():
    from agent_core.state import Ctx as CoreCtx
    from domain.msm.graph.state import Ctx as MsmCtx

    c1 = CoreCtx(tb=object(), llm=object())
    assert c1.ctx is None
    assert c1.ctx_prefix == []
    assert c1.ctx_note == ""

    c2 = MsmCtx(tb=object(), llm=object())
    assert c2.ctx is None
    assert c2.ctx_prefix == []
    assert c2.ctx_note == ""

