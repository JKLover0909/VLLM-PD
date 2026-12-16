"""Generic Vietnamese ordinal phrase parsing.

The helpers here are domain agnostic: callers pass the candidate count (or the
candidate items) plus the nouns that may precede an ordinal ("máy", "con", ...).
"""
from __future__ import annotations

import re
import unicodedata
from typing import Sequence

_NUMBER_WORDS = {
    "nhất": 1, "một": 1, "nhì": 2, "hai": 2, "ba": 3, "bốn": 4, "tư": 4,
    "năm": 5, "sáu": 6, "bảy": 7, "tám": 8, "chín": 9, "mười": 10,
}

_NUM = r"(?:\d+|" + "|".join(_NUMBER_WORDS) + r")"
_EXCLUSION_RE = re.compile(r"^(?:ngoại\s+trừ|trừ)\s+")


def _normalize(text: str | None) -> str:
    return unicodedata.normalize("NFC", str(text or "")).strip().lower()


def _to_int(token: str | None) -> int | None:
    if not token:
        return None
    token = token.strip().lower()
    if token.isdigit():
        return int(token)
    return _NUMBER_WORDS.get(token)


def _slice_pattern(nouns_alt: str) -> re.Pattern[str]:
    noun_part = rf"(?:(?:{nouns_alt})\s+)?" if nouns_alt else ""
    return re.compile(
        rf"(?<!\w)(?:(?P<count>{_NUM})\s+)?{noun_part}"
        rf"(?P<edge>đầu(?:\s+tiên)?|cuối(?:\s+cùng)?)(?!\w)"
    )


def parse_ordinal_indices(text: str, total: int, nouns: Sequence[str] = ()) -> tuple[list[int], bool]:
    """Parse 0-based indices from ``text``. Returns ``(indices, out_of_range)``."""
    total = int(total)
    s = _normalize(text)
    if total <= 0 or not s:
        return [], False

    excluding = False
    exclusion = _EXCLUSION_RE.match(s)
    if exclusion:
        excluding = True
        s = s[exclusion.end():].strip()

    nouns_alt = "|".join(re.escape(_normalize(n)) for n in nouns if n)
    indices: list[int] = []
    out_of_range = False

    saw_marker = False
    slice_match = _slice_pattern(nouns_alt).search(s)
    if slice_match:
        raw_count = slice_match.group("count")
        count = _to_int(raw_count) if raw_count else 1
        count = max(0, min(count or 0, total))
        if slice_match.group("edge").startswith("đầu"):
            indices = list(range(count))
        else:
            indices = list(range(total - count, total))
        saw_marker = True
        s = (s[:slice_match.start()] + " " + s[slice_match.end():]).strip()

    for chunk in re.split(r"[,;]|\bvà\b", s):
        chunk = chunk.strip()
        if not chunk:
            continue
        found: int | None = None
        marker = re.search(rf"(?:thứ|số)\s+({_NUM})(?!\w)", chunk)
        if marker:
            found = _to_int(marker.group(1))
            saw_marker = True
        elif nouns_alt:
            noun_match = re.search(rf"(?:^|\s)(?:{nouns_alt})\s+({_NUM})(?!\w)", chunk)
            if noun_match:
                found = _to_int(noun_match.group(1))
                saw_marker = True
        if found is None and saw_marker and re.fullmatch(_NUM, chunk):
            found = _to_int(chunk)
        if found is None:
            continue
        index = found - 1
        if 0 <= index < total:
            if index not in indices:
                indices.append(index)
        else:
            out_of_range = True

    indices.sort()
    if excluding:
        excluded = set(indices)
        return [i for i in range(total) if i not in excluded], out_of_range
    return indices, out_of_range


def resolve_ordinals(text: str, items: Sequence[str], nouns: Sequence[str] = ()) -> tuple[list[str], bool]:
    """Resolve ordinal phrases against ``items``. Returns ``(resolved_items, out_of_range)``."""
    sequence = list(items)
    indices, out_of_range = parse_ordinal_indices(text, len(sequence), nouns)
    if out_of_range:
        return [], True
    return [sequence[i] for i in indices if 0 <= i < len(sequence)], False
