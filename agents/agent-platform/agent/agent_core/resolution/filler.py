"""Strip conversational filler words from the edges of a text."""
from __future__ import annotations

import re
from typing import Sequence


def _alternation(values: Sequence[str]) -> str:
    words = sorted({str(value).strip().lower() for value in values if str(value).strip()},
                   key=len, reverse=True)
    return "|".join(re.escape(word) for word in words)


def strip_fillers(text: str, trailing: Sequence[str], leading: Sequence[str] = ()) -> str:
    """Remove leading framing words and any number of trailing ``fillers`` from ``text``.

    Fillers are matched as whole words and only at the edges, so ``"máy 11 nhé"``
    becomes ``"máy 11"`` while a filler in the middle is kept. When stripping would
    leave nothing, the original stripped text is returned.
    """
    s = str(text or "").strip()
    original = s
    leading_alt = _alternation(leading)
    trailing_alt = _alternation(trailing)
    leading_pattern = (re.compile(r"^(?:" + leading_alt + r")(?!\w)[\s,.;:!?]*",
                                  re.IGNORECASE)
                       if leading_alt else None)
    trailing_pattern = (re.compile(r"(?<!\w)(?:" + trailing_alt + r")(?!\w)[\s,.;:!?]*$",
                                   re.IGNORECASE)
                        if trailing_alt else None)

    while True:
        previous = s
        if leading_pattern is not None:
            s = leading_pattern.sub("", s).strip()
        if trailing_pattern is not None:
            s = trailing_pattern.sub("", s).strip()
        if not s:
            return original
        if s == previous:
            return s
