import pytest

from agent_core import context_builder as cb


def _turn(i: int, q: str, a: str) -> list[dict]:
    return [
        {"id": 2 * i - 1, "role": "user", "content": q},
        {"id": 2 * i, "role": "assistant", "content": a},
    ]


def test_split_turns_groups_by_user_and_skips_orphans():
    rows = [
        {"role": "assistant", "content": "orphan"},
        {"role": "user", "content": "q1"},
        {"role": "assistant", "content": "a1"},
        {"role": "user", "content": "q2"},
    ]
    assert cb.split_turns(rows) == [[rows[1], rows[2]], [rows[3]]]
    assert cb.split_turns([]) == []


def test_pick_turns_keeps_complete_turns_under_budget():
    t1 = _turn(1, "q1", "a" * 100)      # 1 + 40 = 41 tokens
    t2 = _turn(2, "q2", "b" * 100)      # 41 tokens
    incomplete = [{"id": 5, "role": "user", "content": "q3"}]
    dropped = t1 + t2 + incomplete

    assert cb.pick_turns(dropped, None, 100) == [t1, t2]
    assert cb.pick_turns(dropped, None, 60) == [t1]
    assert cb.pick_turns(dropped, "x" * 50, 60) == []        # 20 + 41 > 60


def test_pick_turns_stops_at_first_turn_that_does_not_fit():
    big = _turn(1, "q1", "a" * 1000)    # 401 tokens
    small = _turn(2, "q2", "b")         # 2 tokens
    assert cb.pick_turns(big + small, None, 100) == []


def test_summary_messages_prefixes_prior_summary_on_first_message_only():
    t1 = _turn(1, "q1", "a1")
    t2 = _turn(2, "q2", "a2")

    assert cb.summary_messages([t1, t2], "S0", "SYS") == [
        {"role": "system", "content": "SYS"},
        {"role": "user", "content": "[Tóm tắt trước đó]\nS0\n\nq1"},
        {"role": "assistant", "content": "a1"},
        {"role": "user", "content": "q2"},
        {"role": "assistant", "content": "a2"},
    ]
    assert cb.summary_messages([t1], None, "SYS")[1] == {"role": "user", "content": "q1"}


def test_summarize_returns_new_summary_and_upto_id():
    seen: list[list[dict]] = []

    def chat(messages):
        seen.append(messages)
        return "  S1  "

    dropped = _turn(1, "q1", "a" * 200) + _turn(2, "q2", "b" * 200)
    out = cb.summarize(dropped, None, budget_tokens=1000, min_drop_tokens=50,
                       system_prompt="SYS", chat=chat)

    assert out == ("S1", 4)
    assert len(seen) == 1
    assert seen[0][0] == {"role": "system", "content": "SYS"}


def test_summarize_skips_small_or_empty_input_without_calling_chat():
    def chat(messages):
        raise AssertionError("chat must not be called")

    assert cb.summarize([], None, budget_tokens=1000, min_drop_tokens=50,
                        system_prompt="SYS", chat=chat) is None
    assert cb.summarize(_turn(1, "q", "a"), None, budget_tokens=1000, min_drop_tokens=50,
                        system_prompt="SYS", chat=chat) is None
    only_user = [{"id": 1, "role": "user", "content": "q" * 500}]
    assert cb.summarize(only_user, None, budget_tokens=1000, min_drop_tokens=50,
                        system_prompt="SYS", chat=chat) is None


def test_summarize_returns_none_for_blank_reply_or_missing_id():
    dropped = _turn(1, "q1", "a" * 200)
    assert cb.summarize(dropped, None, budget_tokens=1000, min_drop_tokens=50,
                        system_prompt="SYS", chat=lambda m: "   ") is None
    no_ids = [{"role": "user", "content": "q1"}, {"role": "assistant", "content": "a" * 200}]
    assert cb.summarize(no_ids, None, budget_tokens=1000, min_drop_tokens=50,
                        system_prompt="SYS", chat=lambda m: "S") is None


def test_summarize_does_not_swallow_chat_errors():
    def chat(messages):
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        cb.summarize(_turn(1, "q1", "a" * 200), None, budget_tokens=1000, min_drop_tokens=50,
                     system_prompt="SYS", chat=chat)


def test_summary_prefix():
    assert cb.summary_prefix(None) == []
    assert cb.summary_prefix("") == []
    assert cb.summary_prefix("S") == [
        {"role": "user", "content": "[Tóm tắt hội thoại trước đó]\nS"},
        {"role": "assistant", "content": "Đã ghi nhận."},
    ]
