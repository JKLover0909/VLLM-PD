"""Knowledge retrieval cho bộ tri thức nghiệp vụ Abnormal (knowledge/*.md).

Hỗ trợ Hybrid RAG: BM25 + Dense Vector (BGE-M3 qua OpenAI-compatible API) hợp nhất bằng RRF.
Tự động fallback về BM25 khi server embedding không khả dụng hoặc timeout.
"""
from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from agent_core.retrieval.bm25 import BM25Index
from agent_core.retrieval.cache import EmbeddingCache
from agent_core.retrieval.embedding import EmbeddingProvider, from_config as embedding_from_config
from agent_core.retrieval.hybrid import HybridRetriever
from agent_core.retrieval.vector import VectorIndex

from . import config

_TOK = re.compile(r"[\wÀ-ỹ]+", re.UNICODE)
_SECRET_HDR = re.compile(r"mật\s*khẩu|password|\bpass\b|\bmk\b", re.I)
_SECRET_KV = re.compile(r"((?:mật\s*khẩu|password)\W{0,3}\s*[:=]\s*\**\s*`?)[^\s`*|,;)]{3,}", re.I)

COVERAGE_MIN = 0.70
COVERAGE_MIN_MULTI = 0.30
DENSE_CONFIDENT_THRESHOLD = 0.52
DENSE_MULTI_FLOOR = 0.47
GROUNDING_DENSE_THRESHOLD = 0.72


def _fold(s: str) -> str:
    """Bỏ dấu tiếng Việt và chuyển chữ thường để so khớp mờ."""
    return "".join(
        c for c in unicodedata.normalize("NFD", str(s or "").casefold())
        if unicodedata.category(c) != "Mn"
    ).strip()


def accented(query: str) -> bool:
    """Kiểm tra câu truy vấn có dấu tiếng Việt hay không."""
    return _fold(query) != query.casefold().strip()


def relevant(hit: dict, query: str = "") -> bool:
    """Gate xác định một chunk tài liệu có thực sự liên quan đến câu hỏi không (Anti-Hallucination)."""
    m = hit.get("matched", 0) or 0
    c = hit.get("coverage", 0.0) or 0.0
    d = hit.get("dense_score", 0.0) or 0.0
    if m >= 2 and c >= COVERAGE_MIN:
        return True
    if d >= DENSE_CONFIDENT_THRESHOLD:
        return True
    if m >= 3 and c >= COVERAGE_MIN_MULTI:
        if hit.get("retrieval_mode") == "hybrid" and accented(query) and d < DENSE_MULTI_FLOOR:
            return False
        return True
    return False


def confident(hits: list[dict], threshold: float | None = None, query: str = "") -> bool:
    if not hits:
        return False
    if threshold is None:
        return relevant(hits[0], query)
    th = threshold
    m = hits[0].get("matched", 0) or 0
    c = hits[0].get("coverage", 0.0) or 0.0
    if m >= 2 and (c >= th or (m >= 3 and c >= COVERAGE_MIN_MULTI)):
        return True
    return (hits[0].get("dense_score", 0.0) or 0.0) >= GROUNDING_DENSE_THRESHOLD


def log_gate(layer: str, hits: list[dict], kept: int, delivered: int, decision: str, query: str = "") -> dict:
    mode = hits[0].get("retrieval_mode", "none") if hits else "none"
    top1_dense = round(float(hits[0].get("dense_score", 0.0) or 0.0), 4) if hits else 0.0
    top2_dense = round(float(hits[1].get("dense_score", 0.0) or 0.0), 4) if len(hits) > 1 else 0.0
    gap = round(top1_dense - top2_dense, 4)
    top1_matched = hits[0].get("matched", 0) if hits else 0
    top1_coverage = round(float(hits[0].get("coverage", 0.0) or 0.0), 4) if hits else 0.0
    return {
        "event": "kb.gate",
        "layer": layer,
        "query": query[:200],
        "mode": mode,
        "top1_dense": top1_dense,
        "top2_dense": top2_dense,
        "gap": gap,
        "top1_matched": top1_matched,
        "top1_coverage": top1_coverage,
        "kept": kept,
        "delivered": delivered,
        "decision": decision,
    }


def _tokens(s: str) -> list[str]:
    """Tách từ đơn vị >= 2 ký tự."""
    return [t.lower() for t in _TOK.findall(s or "") if len(t) >= 2]


def _embed_text(chunk: dict) -> str:
    return f"{chunk['section']}\n{chunk['text']}"


def _parse_frontmatter(content: str) -> tuple[dict, str]:
    if not content.startswith("---"):
        return {}, content
    parts = content.split("---", 2)
    if len(parts) < 3:
        return {}, content
    yaml_text = parts[1]
    body = parts[2].strip()
    meta = {}
    for line in yaml_text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or ":" not in line:
            continue
        k, v = line.split(":", 1)
        k = k.strip()
        v = v.strip().strip("'\"")
        if v.startswith("[") and v.endswith("]"):
            items = [x.strip().strip("'\"") for x in v[1:-1].split(",") if x.strip()]
            meta[k] = items
        else:
            meta[k] = v
    return meta, body


def _split_sections(body: str, title: str) -> list[tuple[str, str]]:
    sections: list[tuple[str, str]] = []
    cur_sec = title
    cur_lines: list[str] = []
    for line in body.splitlines():
        if line.startswith("## "):
            heading = line[3:].strip()
            if cur_lines:
                text = "\n".join(cur_lines).strip()
                if text:
                    sections.append((cur_sec, text))
            cur_sec = f"{title} > {heading}"
            cur_lines = []
        else:
            cur_lines.append(line)
    if cur_lines:
        text = "\n".join(cur_lines).strip()
        if text:
            sections.append((cur_sec, text))
    return sections


def _split_paragraph(text: str, max_len: int = 1200) -> list[str]:
    raw_sentences = [s.strip() for s in re.split(r"(?<=\.)\s+", text.strip()) if s.strip()]
    pieces: list[str] = []
    cur_sentences: list[str] = []
    cur_len = 0
    for s in raw_sentences:
        if not s.endswith("."):
            s = s + "."
        if len(s) > max_len:
            if cur_sentences:
                pieces.append(" ".join(cur_sentences))
                cur_sentences = []
                cur_len = 0
            for i in range(0, len(s), max_len):
                piece = s[i:i + max_len]
                if not piece.endswith("."):
                    piece = piece.rstrip() + "."
                pieces.append(piece)
            continue

        add_len = (1 if cur_sentences else 0) + len(s)
        if cur_sentences and cur_len + add_len > max_len:
            pieces.append(" ".join(cur_sentences))
            cur_sentences = [s]
            cur_len = len(s)
        else:
            cur_sentences.append(s)
            cur_len += add_len
    if cur_sentences:
        pieces.append(" ".join(cur_sentences))
    return pieces


def _split_table(block: str, max_len: int = 2000) -> list[str]:
    lines = block.strip().splitlines()
    if len(lines) < 3 or len(block) <= max_len:
        return [block]
    header = lines[0] + "\n" + lines[1]
    pieces: list[str] = []
    cur_rows: list[str] = []
    cur_len = len(header)
    for row in lines[2:]:
        add_len = 1 + len(row)
        if cur_rows and (cur_len + add_len > max_len):
            pieces.append(header + "\n" + "\n".join(cur_rows))
            cur_rows = [row]
            cur_len = len(header) + 1 + len(row)
        else:
            cur_rows.append(row)
            cur_len += add_len
    if cur_rows:
        pieces.append(header + "\n" + "\n".join(cur_rows))
    return pieces


def _chunk_section(sec_text: str) -> list[str]:
    blocks: list[str] = []
    cur_block: list[str] = []
    in_fence = False
    for line in sec_text.splitlines():
        if line.strip().startswith("```"):
            in_fence = not in_fence
            cur_block.append(line)
        elif not in_fence and not line.strip():
            if cur_block:
                blocks.append("\n".join(cur_block).strip())
                cur_block = []
        else:
            cur_block.append(line)
    if cur_block:
        blocks.append("\n".join(cur_block).strip())

    chunks: list[str] = []
    cur_p: list[str] = []
    cur_p_len = 0

    def flush_p():
        nonlocal cur_p, cur_p_len
        if cur_p:
            chunks.append("\n\n".join(cur_p))
            cur_p = []
            cur_p_len = 0

    for block in blocks:
        lines = block.splitlines()
        is_table = bool(lines) and all(l.strip().startswith("|") for l in lines)
        is_fence = block.startswith("```") and block.endswith("```")

        if is_table:
            flush_p()
            chunks.extend(_split_table(block, 2000))
        elif is_fence:
            flush_p()
            chunks.append(block)
        else:
            if len(block) > 1200:
                flush_p()
                chunks.extend(_split_paragraph(block, 1200))
            else:
                add_len = (2 if cur_p else 0) + len(block)
                if cur_p and (cur_p_len + add_len > 1200):
                    flush_p()
                    cur_p = [block]
                    cur_p_len = len(block)
                else:
                    cur_p.append(block)
                    cur_p_len += add_len
    flush_p()

    return [c for c in chunks if len(c.strip()) >= 30]


class KB:
    def __init__(
        self,
        root: Path | None = None,
        embedding_provider: EmbeddingProvider | None = None,
        cache_dir: Path | None = None,
    ):
        self.root = root or config.KB_DIR
        self.chunks: list[dict] = []
        self._provider = embedding_provider if embedding_provider is not None else embedding_from_config()
        self._cache_dir = cache_dir or config.EMBEDDING_CACHE_DIR
        self._load()

    @staticmethod
    def redact(text: str) -> str:
        out = []
        for line in text.splitlines():
            out.append(_SECRET_KV.sub(r"\1***", line))
        return "\n".join(out)

    def _load(self):
        self.chunks.clear()
        if not self.root.exists():
            return

        for p in sorted(self.root.glob("*.md")):
            try:
                raw = p.read_text(encoding="utf-8")
                meta, body = _parse_frontmatter(raw)
            except Exception:
                continue

            doc_id = meta.get("id") or p.stem
            title = meta.get("title") or doc_id
            aliases = meta.get("aliases") or []
            url = meta.get("url", "")
            redacted_body = self.redact(body)

            for sec, sec_text in _split_sections(redacted_body, title):
                for chunk_text in _chunk_section(sec_text):
                    self.chunks.append({
                        "id": doc_id,
                        "source": p.name,
                        "section": sec,
                        "text": chunk_text,
                        "aliases": aliases,
                        "title": title,
                        "url": url,
                    })

        docs: list[list[str]] = []
        for c in self.chunks:
            indexed = " ".join([c["title"], *c["aliases"], c["section"], c["text"]])
            v1 = _tokens(indexed)
            v2 = _tokens(_fold(indexed))
            docs.append(list(dict.fromkeys(v1 + v2)))
        self.bm25 = BM25Index().fit(docs)

        # Dense vector embedding
        vectors: dict[int, list[float]] = {}
        if self._provider is not None and self.chunks:
            vectors = self._load_vectors(self._provider, self._cache_dir)

        vector_index, embed_fn = None, None
        if vectors:
            vector_index = VectorIndex()
            for i in sorted(vectors):
                vector_index.add(vectors[i], index=i)
            embed_fn = self._provider.embed_query

        self.retriever = HybridRetriever(self.bm25, vector_index, embed_fn)

    def _load_vectors(self, provider: EmbeddingProvider, cache_dir: Path) -> dict[int, list[float]]:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache = EmbeddingCache(cache_dir / "embeddings.json")
        texts = [_embed_text(c) for c in self.chunks]
        vectors = {
            i: v for i, t in enumerate(texts)
            if (v := cache.get(provider.model, t)) is not None
        }
        missing = [i for i in range(len(texts)) if i not in vectors]
        if missing:
            try:
                fresh = provider.embed_texts([texts[i] for i in missing])
                if len(fresh) == len(missing):
                    for i, v in zip(missing, fresh):
                        vectors[i] = v
                    cache.set_many(provider.model, {texts[i]: v for i, v in zip(missing, fresh)})
                    cache.save()
            except Exception:
                # Không ngắt khởi động nếu embedding server tạm thời không gọi được
                pass
        return vectors

    def search(self, query: str, k: int = 3) -> list[dict]:
        q_tokens = list(dict.fromkeys(_tokens(query) + _tokens(_fold(query))))
        if not q_tokens or not self.chunks:
            return []

        n = len(self.chunks)
        ranked = self.retriever.search(query, q_tokens, limit=n, candidate_k=n)
        mode = "hybrid" if any(h.dense_rank is not None for h in ranked) else "bm25_only"

        seen, out = set(), []
        for h in ranked:
            c = self.chunks[h.index]
            if c["section"] in seen:
                continue
            seen.add(c["section"])
            out.append({
                "id": c["id"],
                "source": c["source"],
                "section": c["section"],
                "text": c["text"],
                "url": c["url"],
                "score": h.score,
                "coverage": h.coverage,
                "matched": h.matched,
                "dense_score": h.dense_score,
                "bm25_score": h.bm25_score,
                "retrieval_mode": mode,
            })
            if len(out) == k:
                break
        return out

    def topic_chunks(self, topic_id: str, limit: int = 2) -> list[dict]:
        tid = topic_id.strip().lower()
        res = [
            c for c in self.chunks
            if str(c.get("id") or "").lower() == tid
            or tid in [str(a).lower() for a in c.get("aliases", [])]
            or tid in str(c.get("source") or "").lower()
        ]
        return res[:limit]
