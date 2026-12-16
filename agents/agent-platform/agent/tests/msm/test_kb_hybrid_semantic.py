"""Domain KB hybrid retrieval: dense recall with zero BM25 keyword overlap (offline)."""
from pathlib import Path

from fakes import FakeEmbeddingProvider
from domain.msm import kb

CONCEPTS = [["chứng chỉ", "giấy tờ", "bản scan", "cất", "lưu"], ["lịch", "kế hoạch", "tháng"]]
QUERY = "nơi cất giấy tờ kiểm định"   # shares no folded token with the corpus
KEYS = {"id", "topic", "source", "section", "text", "chat", "url", "aliases", "score", "coverage",
        "matched", "dense_score", "bm25_score", "retrieval_mode"}


def _write(root: Path, rel: str, meta: dict, body: str) -> None:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    fm = "\n".join(f"{k}: [{', '.join(v)}]" if isinstance(v, list) else f"{k}: {v}" for k, v in meta.items())
    p.write_text(f"---\n{fm}\n---\n{body}", encoding="utf-8")


def _plan(root: Path, body: str) -> None:
    _write(root, "topics/plan.md", {"id": "plan", "title": "Kế hoạch hiệu chuẩn", "aliases": ["lịch hiệu chuẩn"],
                                    "url": "/app/plan", "chat": "read"}, body)


def _corpus(root: Path) -> None:
    _write(root, "topics/cert.md", {"id": "cert", "title": "Chứng chỉ hiệu chuẩn", "aliases": ["bản scan chứng chỉ"],
                                    "url": "/app/cert", "chat": "none"},
           "## Tải lên\nMở chi tiết thiết bị, chọn tab Hiệu chuẩn rồi bấm Tải lên để lưu bản scan chứng chỉ.")
    _plan(root, "## Lịch\nLịch theo tháng, lọc theo năm và bộ phận, xuất Excel cho từng phòng ban.")


def _hybrid(root: Path, provider) -> kb.KB:
    return kb.KB(root, embedding_provider=provider, cache_dir=root / "cache")


def test_bm25_alone_finds_nothing_for_paraphrase(tmp_path):
    _corpus(tmp_path)
    hits = kb.KB(tmp_path).search(QUERY)
    assert hits == [] and kb.confident(hits) is False


def test_hybrid_retrieves_paraphrase_with_zero_keyword_overlap(tmp_path):
    _corpus(tmp_path)
    provider = FakeEmbeddingProvider(CONCEPTS)

    hits = _hybrid(tmp_path, provider).search(QUERY)

    top = hits[0]
    assert top["topic"] == "cert"
    assert top["matched"] == 0 and top["coverage"] == 0.0 and top["bm25_score"] == 0.0
    assert top["dense_score"] >= kb.DENSE_CONFIDENT_THRESHOLD
    assert top["retrieval_mode"] == "hybrid"
    assert kb.confident(hits) is True
    assert provider.query_calls == [QUERY]


def test_hit_schema_is_backward_compatible(tmp_path):
    _corpus(tmp_path)
    for k in (kb.KB(tmp_path), _hybrid(tmp_path, FakeEmbeddingProvider(CONCEPTS))):
        hits = k.search("lịch hiệu chuẩn")
        assert hits and all(set(h) == KEYS for h in hits)


def test_dense_confident_rule():
    assert kb.DENSE_CONFIDENT_THRESHOLD == 0.52
    base = {"matched": 0, "coverage": 0.0}
    assert kb.confident([{**base, "dense_score": 0.52}]) is True
    assert kb.confident([{**base, "dense_score": 0.51}]) is False
    assert kb.confident([base]) is False


def test_second_boot_reads_cache_without_embedding_texts(tmp_path):
    _corpus(tmp_path)
    _hybrid(tmp_path, FakeEmbeddingProvider(CONCEPTS))
    assert (tmp_path / "cache" / "embeddings.json").is_file()

    offline = FakeEmbeddingProvider(CONCEPTS, raises=RuntimeError("embedding down"))
    hits = _hybrid(tmp_path, offline).search(QUERY)

    assert offline.text_calls == []
    assert hits[0]["topic"] == "cert" and hits[0]["retrieval_mode"] == "hybrid"


def test_changed_chunk_is_reembedded_alone(tmp_path):
    _corpus(tmp_path)
    _hybrid(tmp_path, FakeEmbeddingProvider(CONCEPTS))
    _plan(tmp_path, "## Lịch\nLịch theo quý, lọc theo năm và bộ phận, xuất PDF cho từng phòng ban.")

    provider = FakeEmbeddingProvider(CONCEPTS)
    _hybrid(tmp_path, provider)

    assert len(provider.text_calls) == 1 and len(provider.text_calls[0]) == 1
    assert "quý" in provider.text_calls[0][0]


def test_without_provider_no_cache_is_touched(tmp_path):
    _corpus(tmp_path)
    hits = kb.KB(tmp_path, cache_dir=tmp_path / "cache").search("lịch hiệu chuẩn")
    assert not (tmp_path / "cache").exists()
    assert {h["retrieval_mode"] for h in hits} == {"bm25_only"}
