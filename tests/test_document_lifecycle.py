"""Private Research lifecycle with in-memory Qdrant and synthetic documents."""

import asyncio
import io
import os
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import HTTPException, UploadFile
from qdrant_client import QdrantClient, models

os.environ["ENABLE_AGENT"] = "false"

from src.api import documents, main
from src.rag.parser import TextChunk
from src.rag.retrieval import DocumentRetrieval
from src.rag.upload_versions import active_versions, document_path
from src.rag.vector_store import VectorStore

SESSION = "00000000-0000-4000-8000-000000000123"


@pytest.fixture
def store(tmp_path, monkeypatch):
    storage = object.__new__(VectorStore)
    storage.upload_root = tmp_path
    storage.client = QdrantClient(":memory:")
    storage.client.create_collection(
        storage.COLLECTION_NAME, vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE)
    )
    monkeypatch.setattr(main, "vector_store", storage)
    monkeypatch.setattr(main, "session_upload_dir", lambda sid: tmp_path / sid)
    monkeypatch.setattr(main, "authorize_session", Mock())
    monkeypatch.setattr(main, "enforce_rate_limit", AsyncMock())
    monkeypatch.setattr(main, "doc_parser", Mock())
    monkeypatch.setattr(main, "embedder", Mock())
    main.embedder.embed_documents.return_value = [[1.0, 0.0]]
    monkeypatch.setattr(main, "session_owner_store", None)
    yield storage
    storage.client.close()


def upload(content=b"replacement"):
    file = UploadFile(io.BytesIO(content), filename="book.pdf")
    return asyncio.run(main.upload_document(SESSION, None, file))


def seed(store):
    root = store.upload_root / SESSION
    pages = root / "_pages" / "book"
    pages.mkdir(parents=True)
    (root / "book.pdf").write_bytes(b"original")
    (pages / "1.png").write_bytes(b"old")
    store.add_chunks(SESSION, [TextChunk("original", "book.pdf", 1, 0, "text")], [[1.0, 0.0]])
    main.doc_parser.process_file.return_value = [TextChunk("replacement", "book.pdf", 1, 0, "text")]
    return root


@pytest.mark.parametrize(("failure", "status"), [
    ("too_large", 413), ("empty", 422), ("embedding", 500), ("upsert", 503), ("publish", 500),
])
def test_failed_replacement_preserves_original_and_preview(store, monkeypatch, failure, status):
    root = seed(store)
    if failure == "too_large":
        monkeypatch.setattr(documents, "MAX_UPLOAD_SIZE_BYTES", 1)
    elif failure == "empty":
        main.doc_parser.process_file.return_value = []
    elif failure == "embedding":
        main.embedder.embed_documents.side_effect = RuntimeError()
    elif failure == "upsert":
        monkeypatch.setattr(store.client, "upsert", Mock(side_effect=TimeoutError()))
    else:
        monkeypatch.setattr(documents, "publish_versions", Mock(side_effect=OSError()))
    with pytest.raises(HTTPException) as error:
        upload()
    assert error.value.status_code == status
    assert (root / "book.pdf").read_bytes() == b"original"
    assert (root / "_pages/book/1.png").read_bytes() == b"old"
    assert store.search(SESSION, [1.0, 0.0])[0].chunk.text == "original"
    assert store.client.count(store.COLLECTION_NAME).count == 1


def test_replacement_publishes_only_one_version_even_if_pruning_fails(store, monkeypatch):
    root = seed(store)
    (root / "book.docx").write_bytes(b"other")
    with monkeypatch.context() as scoped:
        scoped.setattr(store.client, "delete", Mock(side_effect=TimeoutError()))
        upload()
    assert store.get_session_info(SESSION)["num_chunks"] == 1
    assert [r.chunk.text for r in store.search(SESSION, [1.0, 0.0])] == ["replacement"]
    assert store.get_page_image_path(SESSION, "book.pdf", 1) is None
    assert document_path(root, "book.pdf", active_versions(root)).read_bytes() == b"replacement"
    upload(b"next")
    assert store.client.count(store.COLLECTION_NAME).count == 1
    assert (root / "_pages/book/1.png").exists()
    assert asyncio.run(main.remove_file(SESSION, "book.pdf"))["chunks_removed"] == 1
    assert (root / "_pages/book/1.png").exists()
    assert asyncio.run(main.remove_file(SESSION, "book.pdf"))["chunks_removed"] == 0


@pytest.mark.parametrize("action", ["file", "session"])
def test_storage_error_keeps_files_and_owner_for_retry(store, monkeypatch, action):
    root = seed(store)
    owner = Mock()
    monkeypatch.setattr(main, "session_owner_store", owner)
    monkeypatch.setattr(main, "session_owner", lambda: "demo")
    monkeypatch.setattr(main, "EMPLOYEE_AUTH_ENFORCED", True)
    monkeypatch.setattr(store.client, "delete", Mock(side_effect=TimeoutError()))
    with pytest.raises(HTTPException) as error:
        asyncio.run(main.remove_file(SESSION, "book.pdf") if action == "file" else main.delete_session(SESSION))
    assert error.value.status_code == 503
    owner.release.assert_not_called()
    assert (root / "book.pdf").exists()


def test_writes_to_the_same_session_are_serialized(store):
    root = seed(store)
    with documents.session_write(root, main.authorize_session):
        with pytest.raises(HTTPException) as busy:
            asyncio.run(main.delete_session(SESSION))
    assert busy.value.status_code == 409
    assert (root / "book.pdf").exists()


def test_delete_counts_beyond_one_scroll_page(store):
    chunks = [TextChunk("demo", "many.pdf", 1, i, "text") for i in range(1001)]
    store.add_chunks(SESSION, chunks, [[1.0, 0.0]] * len(chunks))
    assert store.remove_file(SESSION, "many.pdf") == 1001


def test_liveness_skips_probes_and_health_coalesces_scroll(monkeypatch):
    store = Mock()
    store.get_session_info.return_value = {"num_chunks": 2, "num_files": 1}
    monkeypatch.setattr(main, "mkac_vector_store", store)
    assert asyncio.run(main.liveness()) == {"status": "alive"}
    store.get_session_info.assert_not_called()
    for _ in range(2):
        assert asyncio.run(main.mkac_knowledge_status())["num_chunks"] == 2
    store.get_session_info.assert_called_once_with("mkac")


def test_readiness_returns_503_for_unavailable_storage(store, monkeypatch):
    monkeypatch.setattr(main, "rag_pipeline", Mock())
    monkeypatch.setattr(main, "mes_query_service", Mock())
    assert main.readiness() == {"status": "ready"}
    monkeypatch.setattr(store.client, "get_collection", Mock(side_effect=TimeoutError()))
    with pytest.raises(HTTPException) as error:
        main.readiness()
    assert error.value.status_code == 503
    assert asyncio.run(main.liveness()) == {"status": "alive"}


def test_unconfirmed_delete_retains_local_copy(store, monkeypatch):
    root = seed(store)
    pending = Mock(status=models.UpdateStatus.ACKNOWLEDGED)
    monkeypatch.setattr(store.client, "delete", Mock(return_value=pending))
    with pytest.raises(HTTPException) as error:
        asyncio.run(main.remove_file(SESSION, "book.pdf"))
    assert error.value.status_code == 503
    assert (root / "book.pdf").exists()


def test_queue_overload_does_not_touch_existing_upload(store, monkeypatch):
    root = seed(store)
    monkeypatch.setattr(main, "upload_active", main.UPLOAD_PROCESSING_CONCURRENCY)
    monkeypatch.setattr(main, "UPLOAD_QUEUE_SIZE", 0)
    with pytest.raises(HTTPException) as error:
        upload()
    assert error.value.status_code == 503
    assert (root / "book.pdf").read_bytes() == b"original"


def test_text_upload_does_not_require_full_session_scroll_for_images(store, monkeypatch):
    root = seed(store)
    pipeline = object.__new__(DocumentRetrieval)
    pipeline.vector_store = store
    probe = Mock(wraps=store.get_session_info)
    monkeypatch.setattr(store, "get_session_info", probe)
    assert pipeline._session_image_paths(SESSION) == []
    probe.assert_not_called()
    image = root / "image.png"
    image.write_bytes(b"synthetic")
    store.add_chunks(SESSION, [TextChunk("image", image.name, 1, 0, "image")], [[1.0, 0.0]])
    assert pipeline._session_image_paths(SESSION) == [image]
