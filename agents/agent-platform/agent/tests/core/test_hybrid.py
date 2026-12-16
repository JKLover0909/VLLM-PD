"""Hybrid retriever: Reciprocal Rank Fusion of BM25 and dense vector results."""
import pytest

from agent_core.retrieval.bm25 import BM25Index, tokenize
from agent_core.retrieval.hybrid import HybridHit, HybridRetriever
from agent_core.retrieval.vector import VectorIndex

DOCS = [tokenize("machine maintenance"), tokenize("other stuff")]


def _dense_index():
    # Doc 0 is closer to [0.1, 0.9], doc 1 to [0.9, 0.1].
    return VectorIndex().fit([[0.1, 0.9], [0.9, 0.1]])


def test_hybrid_rrf_ranking():
    retriever = HybridRetriever(BM25Index().fit(DOCS), _dense_index(),
                                embed_fn=lambda q: [0.95, 0.05])

    hits = retriever.search("servicing devices", terms=["machine"])

    assert all(isinstance(hit, HybridHit) for hit in hits)
    assert [hit.index for hit in hits] == [0, 1]
    assert hits[0].score == pytest.approx(1 / 61 + 1 / 62)
    assert hits[0].bm25_rank == 1
    assert hits[0].dense_rank == 2
    assert hits[1].score == pytest.approx(1 / 61)
    assert hits[1].bm25_rank is None
    assert hits[1].dense_rank == 1


def test_hit_carries_raw_scores_and_bm25_details():
    retriever = HybridRetriever(BM25Index().fit(DOCS), _dense_index(),
                                embed_fn=lambda q: [1.0, 0.0])

    top = retriever.search("machine", terms=["machine"])[0]

    assert top.index == 0
    assert top.bm25_score > 0
    assert top.matched == 1
    assert top.coverage == 1.0
    assert top.dense_score > 0


def test_dense_only_match_when_bm25_finds_nothing():
    retriever = HybridRetriever(BM25Index().fit(DOCS), _dense_index(),
                                embed_fn=lambda q: [0.95, 0.05])

    hits = retriever.search("servicing devices", terms=["unrelated"])

    assert [hit.index for hit in hits] == [1, 0]
    assert hits[0].bm25_rank is None
    assert hits[0].dense_rank == 1
    assert hits[0].bm25_score == 0.0
    assert hits[0].matched == 0


def test_falls_back_to_bm25_when_embed_fn_is_none():
    retriever = HybridRetriever(BM25Index().fit(DOCS), _dense_index())

    hits = retriever.search("machine", terms=["machine"])

    assert [hit.index for hit in hits] == [0]
    assert hits[0].bm25_rank == 1
    assert hits[0].dense_rank is None
    assert hits[0].dense_score == 0.0


def test_falls_back_to_bm25_when_embed_fn_raises():
    def broken(query):
        raise RuntimeError("embedding endpoint down")

    retriever = HybridRetriever(BM25Index().fit(DOCS), _dense_index(), embed_fn=broken)

    hits = retriever.search("machine", terms=["machine"])

    assert [hit.index for hit in hits] == [0]
    assert hits[0].bm25_rank == 1
    assert hits[0].dense_rank is None


def test_falls_back_to_bm25_when_embed_fn_returns_none():
    retriever = HybridRetriever(BM25Index().fit(DOCS), _dense_index(),
                                embed_fn=lambda q: None)

    hits = retriever.search("machine", terms=["machine"])

    assert [hit.index for hit in hits] == [0]
    assert hits[0].dense_rank is None


def test_respects_limit_and_candidate_k():
    retriever = HybridRetriever(BM25Index().fit(DOCS), _dense_index(),
                                embed_fn=lambda q: [0.95, 0.05])

    assert len(retriever.search("machine", terms=["machine"], limit=1)) == 1
    # candidate_k=1 keeps only the BM25 top hit and the dense top hit.
    hits = retriever.search("machine", terms=["machine"], candidate_k=1)
    by_index = {hit.index: hit for hit in hits}
    assert by_index[0].bm25_rank == 1
    assert by_index[0].dense_rank is None
    assert by_index[1].bm25_rank is None
    assert by_index[1].dense_rank == 1
    # Equal RRF scores tie-break on the raw dense score, so doc 1 ranks first.
    assert [hit.index for hit in hits] == [1, 0]


def test_hybrid_types_are_exported_from_package():
    from agent_core.retrieval import HybridHit as ExportedHit
    from agent_core.retrieval import HybridRetriever as ExportedRetriever

    assert ExportedHit is HybridHit
    assert ExportedRetriever is HybridRetriever
