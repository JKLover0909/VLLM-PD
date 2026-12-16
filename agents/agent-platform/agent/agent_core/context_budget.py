"""Context budget estimation and turn-bounded transcript selection."""
from __future__ import annotations

import logging
import math
from typing import Any

from .audit.trace import log

_logger = logging.getLogger(__name__)

CHARS_PER_TOKEN: float = 2.5
SAFETY: float = 0.90


def estimate_tokens(text: str) -> int:
    """Estimate token count from character length (0 for empty text)."""
    if not text:
        return 0
    return math.ceil(len(text) / CHARS_PER_TOKEN)


def _turn_tokens(turn: list[dict[str, Any]]) -> int:
    """Sum estimated tokens for all messages in a turn."""
    return sum(estimate_tokens(str(m.get("content") or "")) for m in turn)


def select_context(
    messages: list[dict[str, Any]],
    budget_tokens: int,
    summary: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Select newest whole turns fitting within budget_tokens * SAFETY (minus summary).

    Walk backwards by whole turns. Return (kept, dropped), both oldest first.
    dropped = every input row older than the first kept row.
    kept always starts on a user row.
    If even the newest turn does not fit, return that newest turn alone as kept
    and log context.over_budget.
    """
    if not messages:
        return [], []

    # Identify turns: each turn starts at a row with role == "user".
    # Rows before the first user row are orphan rows.
    turns: list[list[dict[str, Any]]] = []
    current_turn: list[dict[str, Any]] | None = None

    for msg in messages:
        if msg.get("role") == "user":
            if current_turn is not None:
                turns.append(current_turn)
            current_turn = [msg]
        elif current_turn is not None:
            current_turn.append(msg)
        else:
            # Orphan row before first user row: ignored here, will be in dropped
            pass

    if current_turn is not None:
        turns.append(current_turn)

    # If there are no turns (e.g. only orphan rows without any user row)
    if not turns:
        return [], list(messages)

    summary_tokens = 0
    if summary and isinstance(summary, dict):
        summary_tokens = estimate_tokens(str(summary.get("content") or ""))

    target_budget = budget_tokens * SAFETY - summary_tokens

    # Walk backwards by whole turns
    kept_turns: list[list[dict[str, Any]]] = []
    cumulative_tokens = 0

    for turn in reversed(turns):
        t_tokens = _turn_tokens(turn)
        if cumulative_tokens + t_tokens <= target_budget:
            kept_turns.append(turn)
            cumulative_tokens += t_tokens
        else:
            break

    # If even the newest turn does not fit
    if not kept_turns:
        newest_turn = turns[-1]
        kept_turns = [newest_turn]
        log(
            "context.over_budget",
            turn_tokens=_turn_tokens(newest_turn),
            budget=budget_tokens,
            target_budget=target_budget,
        )
        _logger.warning("context.over_budget: newest turn exceeds history budget")

    # kept_turns was appended in reverse order (newest to oldest), reverse to restore oldest first
    kept_turns.reverse()

    # Flatten kept messages
    kept = [msg for t in kept_turns for msg in t]

    # dropped = every input row older than the first kept row
    first_kept_idx = next(i for i, m in enumerate(messages) if m is kept[0])
    dropped = messages[:first_kept_idx]
    return kept, dropped
