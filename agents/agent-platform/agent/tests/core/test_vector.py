"""Dense vector index: L2-normalized cosine similarity over in-memory vectors."""
import pytest

from agent_core.retrieval.vector import VectorHit, VectorIndex


def test_vector_index_cosine_similarity():
    idx = VectorIndex().fit([[1.0, 0.0], [0.0, 1.0], [0.7071, 0.7071]])

    hits = idx.search([1.0, 0.0], limit=2)

    assert len(hits) == 2
    assert all(isinstance(hit, VectorHit) for hit in hits)
    assert hits[0].index == 0
    assert hits[0].score == pytest.approx(1.0, abs=0.001)
    assert hits[1].index == 2
    assert hits[1].score == pytest.approx(0.7071, abs=0.001)


def test_search_filters_by_min_score():
    idx = VectorIndex().fit([[1.0, 0.0], [0.6, 0.8], [0.0, 1.0]])

    hits = idx.search([1.0, 0.0], min_score=0.9)

    assert [hit.index for hit in hits] == [0]


def test_add_appends_with_sequential_index():
    idx = VectorIndex()
    idx.add([1.0, 0.0])
    idx.add([0.0, 1.0])

    hits = idx.search([0.0, 1.0])

    assert hits[0].index == 1
    assert hits[0].score == pytest.approx(1.0)


def test_add_accepts_explicit_index():
    idx = VectorIndex()
    idx.add([0.0, 1.0], index=7)

    assert [hit.index for hit in idx.search([0.0, 1.0])] == [7]


def test_zero_norm_index_vector_scores_zero_without_error():
    idx = VectorIndex().fit([[0.0, 0.0], [1.0, 0.0]])

    hits = idx.search([1.0, 0.0])

    assert [(hit.index, round(hit.score, 6)) for hit in hits] == [(1, 1.0), (0, 0.0)]


def test_zero_norm_query_returns_no_hits():
    idx = VectorIndex().fit([[1.0, 0.0]])

    assert idx.search([0.0, 0.0]) == []


def test_empty_index_returns_no_hits():
    assert VectorIndex().search([1.0, 0.0]) == []


def test_vector_types_are_exported_from_package():
    from agent_core.retrieval import VectorHit as ExportedHit
    from agent_core.retrieval import VectorIndex as ExportedIndex

    assert ExportedHit is VectorHit
    assert ExportedIndex is VectorIndex
