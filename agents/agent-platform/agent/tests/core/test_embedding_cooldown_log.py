import pytest
from unittest.mock import MagicMock
import requests

from agent_core.audit import trace
from agent_core.retrieval.embedding import OpenAIEmbeddingClient, EmbeddingUnavailableError


def test_embedding_cooldown_logs_and_recovers(tmp_path):
    trace.TRACE.clear()
    current_time = 100.0

    def fake_clock():
        return current_time

    client = OpenAIEmbeddingClient(
        base_url="http://fake-embedding",
        model="fake-model",
        query_timeout=1.5,
        cooldown_s=30.0,
        clock=fake_clock,
    )
    # Mock post to fail with RequestException
    client.s.post = MagicMock(side_effect=requests.RequestException("connection timed out"))

    # (a) failing embed_query logs exactly one "embedding.cooldown_start" event
    with pytest.raises(EmbeddingUnavailableError) as exc_info:
        client.embed_query("test query 1")
    assert "connection timed out" in str(exc_info.value)

    cooldown_events = [e for e in trace.TRACE if e.get("event") == "embedding.cooldown_start"]
    assert len(cooldown_events) == 1
    event = cooldown_events[0]
    assert "connection timed out" in event["error"]
    assert event["cooldown_s"] == 30.0
    assert event["query_timeout_s"] == 1.5

    # (b) second embed_query during cooldown raises without logging another cooldown_start
    with pytest.raises(EmbeddingUnavailableError) as exc_info2:
        client.embed_query("test query 2")
    assert "cooling down" in str(exc_info2.value)

    cooldown_events_2 = [e for e in trace.TRACE if e.get("event") == "embedding.cooldown_start"]
    assert len(cooldown_events_2) == 1

    # (c) after clock advances past cooldown a successful call works
    current_time += 35.0
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {"data": [{"index": 0, "embedding": [0.1, 0.2, 0.3]}]}
    client.s.post = MagicMock(return_value=mock_resp)

    res = client.embed_query("test query 3")
    assert res == [0.1, 0.2, 0.3]

    cooldown_events_3 = [e for e in trace.TRACE if e.get("event") == "embedding.cooldown_start"]
    assert len(cooldown_events_3) == 1
