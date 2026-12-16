"""Text folding shared by the 5M1E domain."""
from __future__ import annotations

import unicodedata
from typing import Any


def fold(text: Any) -> str:
    """Case-fold and strip Vietnamese diacritics for tolerant matching."""
    normalized = unicodedata.normalize("NFD", str(text or "").casefold())
    stripped = "".join(c for c in normalized if unicodedata.category(c) != "Mn")
    return stripped.replace("đ", "d").strip()
