"""Keyword-only retrieval over the 5M1E user guide (``knowledge/fivem1e/*.md``, C12).

BM25 only: no embeddings, no network, no cross-domain import. The loader is the minimal
pattern from ``domain/abnormal/kb.py`` (frontmatter + ``## `` sections + BM25), not the
class. ``config.KB_DIR`` already resolves to ``knowledge/fivem1e``.
"""
from __future__ import annotations

import re
import unicodedata
from pathlib import Path
from typing import Any

from agent_core.retrieval.bm25 import BM25Index, tokenize

from . import config

_MIN_CHUNK_CHARS = 30
_FRONTMATTER = re.compile(r"\A---\s*\n(.*?)\n---\s*\n?", re.S)
_YAML_STRINGS = ("'", '"')


def _fold(text: str) -> str:
    """Lowercase and strip Vietnamese diacritics so queries match without accents."""
    return "".join(
        c for c in unicodedata.normalize("NFD", str(text or "").casefold())
        if unicodedata.category(c) != "Mn"
    ).strip()


def _parse_frontmatter(content: str) -> tuple[dict[str, Any], str]:
    if not content.startswith("---"):
        return {}, content
    parts = content.split("---", 2)
    if len(parts) < 3:
        return {}, content
    meta: dict[str, Any] = {}
    for line in parts[1].splitlines():
        line = line.strip()
        if not line or line.startswith("#") or ":" not in line:
            continue
        key, value = line.split(":", 1)
        value = value.strip()
        if value.startswith("[") and value.endswith("]"):
            meta[key.strip()] = [
                v.strip().strip("".join(_YAML_STRINGS))
                for v in value[1:-1].split(",")
                if v.strip()
            ]
        else:
            meta[key.strip()] = value.strip("".join(_YAML_STRINGS))
    return meta, parts[2].strip()


def _split_sections(body: str, title: str) -> list[tuple[str, str]]:
    """``(section label, text)`` pairs; top-level heading is the title, ``## `` starts a section."""
    sections: list[tuple[str, str]] = []
    current = title
    lines: list[str] = []
    for line in body.splitlines():
        if line.startswith("## "):
            if lines:
                text = "\n".join(lines).strip()
                if text:
                    sections.append((current, text))
            current = f"{title} > {line[3:].strip()}"
            lines = []
        else:
            lines.append(line)
    if lines:
        text = "\n".join(lines).strip()
        if text:
            sections.append((current, text))
    return sections


class GuideKB:
    """Read-only BM25 index over ``knowledge/fivem1e/*.md``; safe to build eagerly."""

    def __init__(self, root: Path | None = None):
        self.root = Path(root) if root is not None else config.KB_DIR
        self.chunks: list[dict] = []
        self._index: BM25Index | None = None
        self._load()

    def _load(self) -> None:
        self.chunks.clear()
        if self.root.exists():
            for path in sorted(self.root.glob("*.md")):
                try:
                    meta, body = _parse_frontmatter(path.read_text(encoding="utf-8"))
                except Exception:
                    continue
                title = str(meta.get("title") or path.stem)
                aliases = " ".join(meta.get("aliases") or [])
                for section, text in _split_sections(body, title):
                    if len(text) >= _MIN_CHUNK_CHARS:
                        self.chunks.append({
                            "section": section,
                            "text": text,
                            "source": path.name,
                            "aliases": aliases,
                        })
        if not self.chunks:
            return
        docs = []
        for chunk in self.chunks:
            indexed = f"{chunk['section']} {chunk['aliases']} {chunk['text']}"
            docs.append(list(dict.fromkeys(tokenize(indexed) + tokenize(_fold(indexed)))))
        self._index = BM25Index().fit(docs)

    def search(self, query: str, k: int = 2) -> list[dict]:
        """Top ``k`` chunks matching at least two query keywords; ``[]`` below that (noise gate)."""
        if self._index is None or not self.chunks:
            return []
        terms = list(dict.fromkeys(tokenize(query) + tokenize(_fold(query))))
        if not terms:
            return []
        out: list[dict] = []
        for hit in self._index.score(terms, limit=len(self.chunks)):
            if hit.matched < 2:
                continue
            chunk = self.chunks[hit.index]
            out.append({
                "section": chunk["section"],
                "text": chunk["text"],
                "source": chunk["source"],
                "matched": hit.matched,
            })
            if len(out) >= max(1, int(k or 2)):
                break
        return out
