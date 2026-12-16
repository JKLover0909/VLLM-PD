"""OpenAI-compatible embedding client: batching, timeouts, error wrapping (no network)."""
from unittest.mock import MagicMock

import pytest
import requests

from agent_core import config
from agent_core.retrieval import embedding
from agent_core.retrieval.embedding import (EmbeddingProviderError, EmbeddingUnavailableError,
                                            OpenAIEmbeddingClient)


def _resp(vectors, status=200, reverse=False):
    data = [{"embedding": v, "index": i} for i, v in enumerate(vectors)]
    if reverse:
        data.reverse()
    return MagicMock(status_code=status, json=lambda: {"data": data})


def _client(**kw):
    return OpenAIEmbeddingClient(base_url="http://mock-emb/v1/", model="bge-m3", api_key="",
                                 timeout=9.0, query_timeout=0.5, **kw)


def test_openai_embedding_client_success():
    client = _client()
    client.s.post = MagicMock(return_value=_resp([[0.1, 0.2, 0.3]]))

    assert client.embed_query("test query") == [0.1, 0.2, 0.3]
    args, kwargs = client.s.post.call_args
    assert args[0] == "http://mock-emb/v1/embeddings"
    assert kwargs["json"] == {"model": "bge-m3", "input": ["test query"]}
    assert kwargs["timeout"] == 0.5


def test_embed_texts_batches_orders_by_index_and_uses_init_timeout(monkeypatch):
    monkeypatch.setattr(embedding, "BATCH_SIZE", 2)
    client = _client()
    client.s.post = MagicMock(side_effect=[_resp([[1.0], [2.0]], reverse=True), _resp([[3.0]])])

    assert client.embed_texts(["a", "b", "c"]) == [[1.0], [2.0], [3.0]]
    assert client.s.post.call_count == 2
    assert [c.kwargs["json"]["input"] for c in client.s.post.call_args_list] == [["a", "b"], ["c"]]
    assert all(c.kwargs["timeout"] == 9.0 for c in client.s.post.call_args_list)


def test_embed_texts_empty_makes_no_request():
    client = _client()
    client.s.post = MagicMock()

    assert client.embed_texts([]) == []
    client.s.post.assert_not_called()


@pytest.mark.parametrize("exc", [requests.Timeout("slow"), requests.ConnectionError("down")])
def test_request_exceptions_are_wrapped(exc):
    client = _client()
    client.s.post = MagicMock(side_effect=exc)

    with pytest.raises(EmbeddingProviderError):
        client.embed_query("q")


def test_http_error_is_wrapped():
    client = _client()
    client.s.post = MagicMock(return_value=_resp([], status=503))

    with pytest.raises(EmbeddingProviderError, match="503"):
        client.embed_texts(["a"])


def test_malformed_body_is_wrapped():
    client = _client()
    client.s.post = MagicMock(return_value=MagicMock(status_code=200, json=lambda: {"oops": 1}))

    with pytest.raises(EmbeddingProviderError):
        client.embed_query("q")


def test_vector_count_mismatch_is_wrapped():
    client = _client()
    client.s.post = MagicMock(return_value=_resp([[1.0]]))

    with pytest.raises(EmbeddingProviderError):
        client.embed_texts(["a", "b"])


def test_authorization_header_only_with_key():
    assert "Authorization" not in _client().s.headers
    keyed = OpenAIEmbeddingClient(base_url="http://x/v1", model="m", api_key="k")
    assert keyed.s.headers["Authorization"] == "Bearer k"


def test_defaults_come_from_config(monkeypatch):
    monkeypatch.setattr(config, "EMBEDDING_BASE_URL", "http://cfg/v1")
    monkeypatch.setattr(config, "EMBEDDING_MODEL", "cfg-model")
    monkeypatch.setattr(config, "EMBEDDING_API_KEY", "")
    monkeypatch.setattr(config, "EMBEDDING_INIT_TIMEOUT_S", 7.0)
    monkeypatch.setattr(config, "EMBEDDING_QUERY_TIMEOUT_S", 0.9)

    client = OpenAIEmbeddingClient()

    assert (client.base_url, client.model, client.timeout, client.query_timeout) == \
        ("http://cfg/v1", "cfg-model", 7.0, 0.9)


def test_from_config_respects_enabled_flag(monkeypatch):
    monkeypatch.setattr(config, "EMBEDDING_ENABLED", False)
    assert embedding.from_config() is None
    monkeypatch.setattr(config, "EMBEDDING_ENABLED", True)
    assert isinstance(embedding.from_config(), OpenAIEmbeddingClient)


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def test_connection_error_starts_cooldown():
    clock = Clock()
    client = _client(cooldown_s=30.0, clock=clock)
    client.s.post = MagicMock(side_effect=requests.ConnectionError("down"))

    with pytest.raises(EmbeddingUnavailableError):
        client.embed_query("q")
    with pytest.raises(EmbeddingUnavailableError, match="embedding cooling down"):
        client.embed_query("q")
    clock.t += 29.9
    with pytest.raises(EmbeddingUnavailableError, match="embedding cooling down"):
        client.embed_query("q")
    assert client.s.post.call_count == 1

    clock.t += 0.2
    client.s.post = MagicMock(return_value=_resp([[0.5]]))
    assert client.embed_query("q") == [0.5]


@pytest.mark.parametrize("post", [MagicMock(side_effect=requests.Timeout("slow")),
                                  MagicMock(return_value=_resp([], status=503))])
def test_timeout_and_5xx_start_cooldown(post):
    client = _client(cooldown_s=30.0, clock=Clock())
    client.s.post = post
    for _ in range(3):
        with pytest.raises(EmbeddingUnavailableError):
            client.embed_query("q")
    assert post.call_count == 1


@pytest.mark.parametrize("resp", [_resp([], status=400),
                                  MagicMock(status_code=200, json=lambda: {"oops": 1})])
def test_4xx_and_malformed_do_not_start_cooldown(resp):
    client = _client(cooldown_s=30.0, clock=Clock())
    client.s.post = MagicMock(return_value=resp)
    for _ in range(2):
        with pytest.raises(EmbeddingProviderError) as e:
            client.embed_query("q")
        assert not isinstance(e.value, EmbeddingUnavailableError)
    assert client.s.post.call_count == 2


def test_embed_texts_ignores_cooldown():
    client = _client(cooldown_s=30.0, clock=Clock())
    client.s.post = MagicMock(side_effect=requests.ConnectionError("down"))
    with pytest.raises(EmbeddingUnavailableError):
        client.embed_query("q")
    client.s.post = MagicMock(return_value=_resp([[1.0]]))
    assert client.embed_texts(["a"]) == [[1.0]]


def test_embed_query_truncates_long_input():
    client = _client()
    client.s.post = MagicMock(return_value=_resp([[1.0]]))
    client.embed_query("x" * 5000)
    assert client.s.post.call_args.kwargs["json"]["input"] == ["x" * embedding.QUERY_MAX_CHARS]
    assert embedding.QUERY_MAX_CHARS == 2000


def test_cooldown_default_from_config(monkeypatch):
    monkeypatch.setattr(config, "EMBEDDING_COOLDOWN_S", 12.0)
    assert OpenAIEmbeddingClient(base_url="http://x/v1", model="m", api_key="").cooldown_s == 12.0
