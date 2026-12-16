"""Payload fingerprinting for detecting plan changes between preview and confirmation."""
from __future__ import annotations

from .gate import PendingAction


def compute_fingerprint(action: PendingAction,
                        volatile_keys: set[str] = frozenset()) -> list[tuple]:
    """Return the comparable shape of an action: (api, verb, payload) per step.

    ``volatile_keys`` are payload keys the domain considers timestamp noise
    (for example auto-updated dates); they are excluded so a benign refresh
    cannot cause an endless CHANGED loop.
    """
    return [(s.api, s.verb, {k: v for k, v in s.payload.items() if k not in volatile_keys})
            for s in action.steps]
