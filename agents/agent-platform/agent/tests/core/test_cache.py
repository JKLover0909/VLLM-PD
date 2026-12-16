"""Embedding cache: content-hash keys, tolerant load, atomic save (no network)."""
import hashlib
import json
import os

import pytest

from agent_core.retrieval.cache import EmbeddingCache


def test_embedding_cache_roundtrip(tmp_path):
    cache_file = tmp_path / "cache" / "embeddings.json"
    cache = EmbeddingCache(cache_file)
    cache.set_many("bge-m3", {"hello": [0.1, 0.2]})
    cache.save()

    loaded = EmbeddingCache(cache_file)
    assert loaded.get("bge-m3", "hello") == [0.1, 0.2]
    assert loaded.get("bge-m3", "unknown") is None


def test_key_is_sha256_of_model_and_text(tmp_path):
    assert EmbeddingCache.cache_key("m", "t") == hashlib.sha256(b"m:t").hexdigest()
    cache = EmbeddingCache(tmp_path / "e.json")
    cache.set_many("bge-m3", {"hello": [1.0]})
    assert cache.get("other-model", "hello") is None


def test_file_format(tmp_path):
    cache_file = tmp_path / "e.json"
    cache = EmbeddingCache(cache_file)
    cache.set_many("m", {"t": [1, 2]})
    cache.save()

    data = json.loads(cache_file.read_text(encoding="utf-8"))
    assert data == {"version": 1, "entries": {EmbeddingCache.cache_key("m", "t"): [1.0, 2.0]}}


@pytest.mark.parametrize("content", ["{not json", "[]", '{"version": 2, "entries": {}}',
                                     '{"version": 1, "entries": []}'])
def test_unreadable_file_loads_empty(tmp_path, content):
    cache_file = tmp_path / "e.json"
    cache_file.write_text(content, encoding="utf-8")

    assert EmbeddingCache(cache_file).get("m", "t") is None


def test_save_without_changes_writes_nothing(tmp_path):
    cache_file = tmp_path / "sub" / "e.json"
    EmbeddingCache(cache_file).save()
    assert not cache_file.parent.exists()


def test_save_leaves_no_temp_files(tmp_path):
    cache = EmbeddingCache(tmp_path / "e.json")
    cache.set_many("m", {"t": [1.0]})
    cache.save()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["e.json"]


def test_failed_replace_keeps_old_file_and_cleans_temp(tmp_path, monkeypatch):
    cache_file = tmp_path / "e.json"
    first = EmbeddingCache(cache_file)
    first.set_many("m", {"old": [1.0]})
    first.save()
    before = cache_file.read_text(encoding="utf-8")

    second = EmbeddingCache(cache_file)
    second.set_many("m", {"new": [2.0]})

    def boom(src, dst):
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError):
        second.save()

    assert cache_file.read_text(encoding="utf-8") == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["e.json"]
