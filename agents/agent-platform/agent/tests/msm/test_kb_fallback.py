"""Domain KB falls back to BM25 when the embedding provider fails (offline)."""
from unittest.mock import MagicMock

import requests

from agent_core.retrieval.cache import EmbeddingCache
from agent_core.retrieval.embedding import OpenAIEmbeddingClient
from fakes import FakeEmbeddingProvider
from domain.msm import kb
from test_kb_hybrid_semantic import CONCEPTS, QUERY, _corpus, _hybrid

BM25_QUERY = "lịch hiệu chuẩn"


def _topics(hits):
    return [h["topic"] for h in hits]


def test_unit_tests_run_with_embedding_disabled():
    from agent_core import config
    assert config.EMBEDDING_ENABLED is False


def test_boot_embedding_error_falls_back_to_bm25(tmp_path):
    _corpus(tmp_path)
    provider = FakeEmbeddingProvider(CONCEPTS, raises=RuntimeError("embedding down"))

    k = _hybrid(tmp_path, provider)
    hits = k.search(BM25_QUERY)

    assert _topics(hits) == _topics(kb.KB(tmp_path).search(BM25_QUERY)) == ["plan", "cert"]
    assert {h["retrieval_mode"] for h in hits} == {"bm25_only"}
    assert k.search(QUERY) == []
    assert provider.query_calls == []                       # no vectors → queries never embedded
    assert not (tmp_path / "cache" / "embeddings.json").exists()


def test_query_embedding_error_falls_back_to_bm25(tmp_path):
    _corpus(tmp_path)
    provider = FakeEmbeddingProvider(CONCEPTS, query_raises=RuntimeError("timeout"))

    hits = _hybrid(tmp_path, provider).search(BM25_QUERY)

    assert _topics(hits) == ["plan", "cert"]
    assert {h["retrieval_mode"] for h in hits} == {"bm25_only"}
    assert provider.query_calls == [BM25_QUERY]


def _client(post):
    client = OpenAIEmbeddingClient(base_url="http://embed.invalid/v1", model="bge-m3", api_key="")
    client.s.post = post
    return client


def test_connect_timeout_from_real_client_falls_back(tmp_path):
    _corpus(tmp_path)
    client = _client(MagicMock(side_effect=requests.ConnectTimeout("boom")))

    hits = _hybrid(tmp_path, client).search(BM25_QUERY)

    assert _topics(hits) == ["plan", "cert"]
    assert {h["retrieval_mode"] for h in hits} == {"bm25_only"}
    assert client.s.post.call_count == 1                    # boot only


def test_http_500_from_real_client_falls_back(tmp_path):
    _corpus(tmp_path)
    client = _client(MagicMock(return_value=MagicMock(status_code=500)))

    hits = _hybrid(tmp_path, client).search(BM25_QUERY)

    assert _topics(hits) == ["plan", "cert"]
    assert client.s.post.call_count == 1


def test_cache_save_failure_does_not_break_boot(tmp_path, monkeypatch):
    _corpus(tmp_path)

    def boom(self):
        raise OSError("read-only")

    monkeypatch.setattr(EmbeddingCache, "save", boom)
    hits = _hybrid(tmp_path, FakeEmbeddingProvider(CONCEPTS)).search(QUERY)

    assert hits[0]["topic"] == "cert" and hits[0]["retrieval_mode"] == "hybrid"
