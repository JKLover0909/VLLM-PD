"""Pure helpers for cumulative conversation summaries; the caller injects the LLM call and owns storage."""
from __future__ import annotations

from typing import Callable

from .context_budget import estimate_tokens

SUMMARY_PREFIX_LABEL = "[Tóm tắt hội thoại trước đó]"
SUMMARY_ACK = "Đã ghi nhận."
PRIOR_SUMMARY_LABEL = "[Tóm tắt trước đó]"


def split_turns(rows: list[dict]) -> list[list[dict]]:
    """Group transcript rows into turns: each ``role == "user"`` row starts a turn.

    Rows before the first user row are skipped; the row dicts themselves are returned.
    """
    turns: list[list[dict]] = []
    cur: list[dict] | None = None
    for m in rows:
        if m.get("role") == "user":
            if cur is not None:
                turns.append(cur)
            cur = [m]
        elif cur is not None:
            cur.append(m)
    if cur is not None:
        turns.append(cur)
    return turns


def pick_turns(dropped: list[dict], prior_summary: str | None, budget_tokens: int) -> list[list[dict]]:
    """Oldest-first turns that fit the budget together with the prior summary.

    Stops at the first turn that does not fit, so the remaining turns can be
    summarised on a later call.
    """
    valid = [t for t in split_turns(dropped) if t and t[-1].get("role") == "assistant"]
    kept: list[list[dict]] = []
    cur = estimate_tokens(prior_summary or "")
    for turn in valid:
        cost = sum(estimate_tokens(str(m.get("content") or "")) for m in turn)
        if cur + cost <= budget_tokens:
            kept.append(turn)
            cur += cost
        else:
            break
    return kept


def summary_messages(turns: list[list[dict]], prior_summary: str | None, system_prompt: str) -> list[dict]:
    """Build the chat request for the summary call from complete turns."""
    msgs = [{"role": "system", "content": system_prompt}]
    is_first = True
    for turn in turns:
        for m in turn:
            content = m.get("content", "")
            if is_first and prior_summary:
                content = f"{PRIOR_SUMMARY_LABEL}\n{prior_summary}\n\n{content}"
            is_first = False
            msgs.append({"role": m.get("role", "user"), "content": content})
    return msgs


def summarize(
    dropped: list[dict],
    prior_summary: str | None,
    *,
    budget_tokens: int,
    min_drop_tokens: int,
    system_prompt: str,
    chat: Callable[[list[dict]], str],
) -> tuple[str, int] | None:
    """Summarise ``dropped`` turns via the injected ``chat`` call.

    Returns ``(new_summary, upto_id)`` or ``None`` when nothing qualifies (empty
    or tiny input, no complete turn, blank reply, or a turn without ids).
    Exceptions from ``chat`` propagate unchanged.
    """
    if not dropped:
        return None
    dropped_tokens = sum(estimate_tokens(str(m.get("content") or "")) for m in dropped)
    if dropped_tokens < min_drop_tokens:
        return None
    turns = pick_turns(dropped, prior_summary, budget_tokens)
    if not turns:
        return None
    upto = turns[-1][-1].get("id") or 0
    text = (chat(summary_messages(turns, prior_summary, system_prompt)) or "").strip()
    if text and upto:
        return (text, upto)
    return None


def summary_prefix(summary: str | None) -> list[dict]:
    """Context prefix messages replaying the stored summary."""
    if not summary:
        return []
    return [
        {"role": "user", "content": f"{SUMMARY_PREFIX_LABEL}\n{summary}"},
        {"role": "assistant", "content": SUMMARY_ACK},
    ]
