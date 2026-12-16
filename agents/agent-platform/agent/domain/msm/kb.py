"""Knowledge retrieval cho tài liệu nghiệp vụ (HDSD, phân quyền, pipeline).

Bản prototype: chunk theo heading Markdown + chấm điểm BM25 đơn giản (không cần GPU).
Bản production: BM25 + dense (bge-m3) hợp nhất bằng RRF khi có embedding provider; không có thì chỉ BM25.
CHỈ index tài liệu nghiệp vụ — KHÔNG index file 02 (mật khẩu) và không index dữ liệu dump
(số liệu phải lấy live qua API).
"""
from __future__ import annotations

from pathlib import Path
import re
import unicodedata

from agent_core.retrieval.bm25 import BM25Index
from agent_core.retrieval.cache import EmbeddingCache
from agent_core.retrieval.embedding import EmbeddingProvider
from agent_core.retrieval.hybrid import HybridRetriever
from agent_core.retrieval.vector import VectorIndex

from . import config, frontmatter
from .rules import _fold
from .trace import log

_TOK = re.compile(r"[\wÀ-ỹ]+", re.UNICODE)
_SECRET_HDR = re.compile(r"mật\s*khẩu|password|\bpass\b|\bmk\b", re.I)
_SECRET_KV = re.compile(r"((?:mật\s*khẩu|password)\W{0,3}\s*[:=]\s*\**\s*`?)[^\s`*|,;)]{3,}", re.I)

COVERAGE_MIN = 0.70
COVERAGE_MIN_MULTI = 0.30
DENSE_CONFIDENT_THRESHOLD = 0.52
DENSE_MULTI_FLOOR = 0.47
GROUNDING_DENSE_THRESHOLD = 0.72


def accented(query: str) -> bool:
    return _fold(query) != query.casefold().strip()


def relevant(hit: dict, query: str = "") -> bool:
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
    if not mode:
        mode = "none"
    top1_dense = round(float(hits[0].get("dense_score", 0.0) or 0.0), 4) if hits else 0.0
    top2_dense = round(float(hits[1].get("dense_score", 0.0) or 0.0), 4) if len(hits) > 1 else 0.0
    gap = round(top1_dense - top2_dense, 4)
    top1_matched = hits[0].get("matched", 0) if hits else 0
    top1_coverage = round(float(hits[0].get("coverage", 0.0) or 0.0), 4) if hits else 0.0
    return log(
        "kb.gate",
        layer=layer,
        query=query[:200],
        accented=accented(query),
        mode=mode,
        top1_dense=top1_dense,
        top2_dense=top2_dense,
        gap=gap,
        top1_matched=top1_matched,
        top1_coverage=top1_coverage,
        kept=kept,
        delivered=delivered,
        decision=decision,
    )


def _embed_text(chunk: dict) -> str:
    return f"{chunk['section']}\n{chunk['text']}"


def _tokens(s: str) -> list[str]:
    return [t.lower() for t in _TOK.findall(s) if len(t) > 1]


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

    return [c for c in chunks if len(c.strip()) >= 40]


class KB:
    def __init__(self, root: Path | None = None, embedding_provider: EmbeddingProvider | None = None,
                 cache_dir: Path | None = None):
        self.chunks: list[dict] = []
        root = root or config.KB_DIR
        if root.exists():
            topics_dir = root / "topics"
            topic_metas = {}
            if topics_dir.exists():
                for p in sorted(topics_dir.glob("*.md")):
                    try:
                        text = p.read_text(encoding="utf-8")
                        meta, body = frontmatter.parse(text)
                    except ValueError:
                        log("kb.bad_file", path=str(p))
                        continue
                    topic_id = meta.get("id") or p.stem
                    topic_metas[topic_id] = meta
                    source = p.relative_to(root).as_posix()
                    redacted_body = self.redact(body)
                    title = meta.get("title", "")
                    aliases = meta.get("aliases", [])
                    chat = meta.get("chat", "none")
                    url = meta.get("url", "")

                    for sec, sec_text in _split_sections(redacted_body, title):
                        for chunk_text in _chunk_section(sec_text):
                            self.chunks.append({
                                "id": topic_id,
                                "topic": topic_id,
                                "source": source,
                                "section": sec,
                                "text": chunk_text,
                                "chat": chat,
                                "url": url,
                                "aliases": aliases,
                                "_title": title,
                            })

            faq_dir = root / "faq"
            if faq_dir.exists():
                for p in sorted(faq_dir.glob("*.md")):
                    try:
                        text = p.read_text(encoding="utf-8")
                        meta, body = frontmatter.parse(text)
                    except ValueError:
                        log("kb.bad_file", path=str(p))
                        continue
                    faq_id = meta.get("id") or p.stem
                    topic_id = meta.get("topic", "")
                    source = p.relative_to(root).as_posix()
                    redacted_body = self.redact(body).strip()
                    title = meta.get("title", "")
                    aliases = meta.get("aliases", [])
                    chat = meta.get("chat", "none")
                    topic_meta = topic_metas.get(topic_id, {})
                    url = topic_meta.get("url", "")
                    section = f"Hỏi đáp > {title}"
                    self.chunks.append({
                        "id": faq_id,
                        "topic": topic_id,
                        "source": source,
                        "section": section,
                        "text": redacted_body,
                        "chat": chat,
                        "url": url,
                        "aliases": aliases,
                        "_title": title,
                    })

        docs: list[list[str]] = []
        for c in self.chunks:
            title = c.pop("_title", "")
            indexed_text = " ".join([title, *c["aliases"], c["section"], c["text"]])
            docs.append(_tokens(_fold(unicodedata.normalize("NFC", indexed_text))))
        self.bm25 = BM25Index().fit(docs)

        vectors: dict[int, list[float]] = {}
        if embedding_provider is not None and self.chunks:
            vectors = self._load_vectors(embedding_provider, cache_dir or config.EMBEDDING_CACHE_DIR)
        vector_index, embed_fn = None, None
        if vectors:
            vector_index = VectorIndex()
            for i in sorted(vectors):
                vector_index.add(vectors[i], index=i)
            embed_fn = embedding_provider.embed_query
        self.retriever = HybridRetriever(self.bm25, vector_index, embed_fn)

    def _load_vectors(self, provider: EmbeddingProvider, cache_dir: Path) -> dict[int, list[float]]:
        """Vectors from the cache, embedding only what changed; boot never fails on the server."""
        cache = EmbeddingCache(cache_dir / "embeddings.json")
        texts = [_embed_text(c) for c in self.chunks]
        vectors = {i: v for i, t in enumerate(texts)
                   if (v := cache.get(provider.model, t)) is not None}
        missing = [i for i in range(len(texts)) if i not in vectors]
        if missing:
            try:
                fresh = provider.embed_texts([texts[i] for i in missing])
                if len(fresh) != len(missing):
                    raise ValueError("embedding count mismatch")
            except Exception as e:  # noqa: BLE001 - cache/vector search is optional
                log("kb.embedding_boot_skipped", missing=len(missing), error=str(e)[:200])
                return vectors
            for i, v in zip(missing, fresh):
                vectors[i] = v
            cache.set_many(provider.model, {texts[i]: v for i, v in zip(missing, fresh)})
            try:
                cache.save()
            except OSError as e:
                log("kb.embedding_cache_save_failed", error=str(e)[:200])
        log("kb.embedding_ready", chunks=len(self.chunks), vectors=len(vectors), embedded=len(missing))
        return vectors

    @staticmethod
    def redact(text: str) -> str:
        """Che cột mật khẩu trong bảng Markdown (doc 03 §3.1 có cột 'Mật khẩu') + chuỗi 'mật khẩu: xxx'.
        Agent không bao giờ được trả mật khẩu cho người dùng, kể cả mật khẩu môi trường test."""
        out, secret_cols = [], set()
        for line in text.splitlines():
            s = line.strip()
            if s.startswith("|") and s.endswith("|"):
                cells = s[1:-1].split("|")
                if any(_SECRET_HDR.search(c) for c in cells):
                    secret_cols = {i for i, c in enumerate(cells) if _SECRET_HDR.search(c)}
                elif secret_cols and not set(s) <= set("|:- "):
                    cells = ["***" if i in secret_cols else c for i, c in enumerate(cells)]
                    line = "|" + "|".join(cells) + "|"
            else:
                secret_cols = set()
            out.append(_SECRET_KV.sub(r"\1***", line))
        return "\n".join(out)

    def search(self, query: str, k: int = 5) -> list[dict]:
        q = list(dict.fromkeys(_tokens(_fold(query))))
        if not q or not self.chunks:
            return []
        n = len(self.chunks)
        ranked = self.retriever.search(query, q, limit=n, candidate_k=n)
        mode = "hybrid" if any(h.dense_rank is not None for h in ranked) else "bm25_only"
        seen, out = set(), []
        for h in ranked:
            c = self.chunks[h.index]
            if c["section"] in seen:
                continue
            seen.add(c["section"])
            out.append({"id": c["id"], "topic": c["topic"], "source": c["source"], "section": c["section"],
                        "text": c["text"], "chat": c["chat"], "url": c["url"], "aliases": c["aliases"],
                        "score": h.score, "coverage": h.coverage, "matched": h.matched,
                        "dense_score": h.dense_score, "bm25_score": h.bm25_score, "retrieval_mode": mode})
            if len(out) == k:
                break
        return out

    def topic_chunks(self, topic_id: str, limit: int = 2) -> list[dict]:
        """Lấy trực tiếp các chunk của một topic theo id (011: ground theo trang web đang mở)."""
        res = []
        for c in self.chunks:
            if c.get("id") == topic_id or c.get("topic") == topic_id or c.get("source", "").endswith(f"{topic_id}.md"):
                res.append(c)
                if len(res) >= limit:
                    break
        return res
