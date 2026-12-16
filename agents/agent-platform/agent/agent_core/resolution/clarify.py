"""Generic candidate lookup: normalized equality, prefix/substring, then fuzzy match."""
from __future__ import annotations

import difflib
import re
from typing import Sequence


def normalize_key(raw: str | None) -> str:
    """Drop every non-alphanumeric character and casefold. Empty input → ''."""
    if not raw:
        return ""
    return re.sub(r"[\W_]", "", str(raw).casefold())


def find_near_candidates(query: str, catalog_ids: Sequence[str], limit: int = 3,
                         threshold: float = 0.75) -> list[str]:
    """Return up to ``limit`` catalog ids near ``query``.

    Order: exact normalized match, prefix/substring match, then similarity
    (``difflib`` ratio at least ``threshold``).
    """
    q = normalize_key(query)
    if not q or limit <= 0:
        return []
    unique = [(i, normalize_key(i)) for i in dict.fromkeys(catalog_ids) if i]

    exact = [i for i, n in unique if n == q]
    if exact:
        return exact[:limit]

    partial = [i for i, n in unique if n and (n.startswith(q) or q in n or n in q)]
    if partial:
        partial.sort(key=lambda i: (len(normalize_key(i)), i))
        return partial[:limit]

    scored = []
    for i, n in unique:
        if not n:
            continue
        ratio = difflib.SequenceMatcher(None, q, n).ratio()
        if ratio >= threshold:
            scored.append((ratio, i))
    scored.sort(key=lambda pair: (-pair[0], pair[1]))
    return [i for _, i in scored][:limit]
