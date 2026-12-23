"""Session-scoped document writes. Run these blocking operations in a worker."""

import fcntl
import logging
import shutil
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

from fastapi import HTTPException, UploadFile

from src.api.config import MAX_UPLOAD_SIZE_BYTES, MAX_UPLOAD_SIZE_MB
from src.rag.parser import DocumentLimitError, DocumentProcessingTimeout
from src.rag.upload_versions import active_versions, document_path, publish_versions
from src.rag.vector_store import VectorStore, VectorWriteError

logger = logging.getLogger(__name__)


@contextmanager
def session_write(directory: Path, authorize):
    """Serialize writes across workers, including deletion of the session itself."""
    locks = directory.parent / ".locks"
    locks.mkdir(parents=True, exist_ok=True)
    with (locks / directory.name).open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise HTTPException(409, "Document operation in progress.", headers={"Retry-After": "2"}) from None
        authorize(directory.name)
        try:
            yield
        except VectorWriteError:
            raise HTTPException(503, "Document storage unavailable. Please retry.") from None
        except OSError:
            raise HTTPException(500, "Could not update the document files.") from None


def _remove_legacy(directory: Path, filename: str) -> None:
    legacy = directory / filename
    legacy.unlink(missing_ok=True)
    if legacy.stem in {".", ".."}:
        return
    pages = directory / "_pages" / legacy.stem
    if pages.is_dir() and not any(p.is_file() and p.stem == legacy.stem for p in directory.iterdir()):
        shutil.rmtree(pages)


def _write_file(file: UploadFile, path: Path) -> int:
    size = 0
    with path.open("xb") as out:
        while chunk := file.file.read(1024 * 1024):
            size += len(chunk)
            if size > MAX_UPLOAD_SIZE_BYTES:
                raise HTTPException(413, f"File exceeds the {MAX_UPLOAD_SIZE_MB} MB upload limit.")
            out.write(chunk)
    return size


def upload(directory: Path, filename: str, file: UploadFile, store: VectorStore, parser, embedder, authorize):
    with session_write(directory, authorize):
        versions = active_versions(directory)
        version = uuid4().hex
        versions[filename] = version
        staged = document_path(directory, filename, versions)
        staged.parent.mkdir(parents=True)
        write_started = False
        try:
            size = _write_file(file, staged)
            chunks = parser.process_file(staged, image_output_dir=staged.parent / "_pages")
            if not chunks:
                raise HTTPException(422, "Could not extract any content from the file.")
            embeddings = embedder.embed_documents([chunk.text for chunk in chunks])
            write_started = True
            store.add_chunks(directory.name, chunks, embeddings, version=version)
            publish_versions(directory, versions)
        except Exception as exc:
            if write_started:
                try:
                    store.discard_versions(directory.name, filename, version, keep=False)
                except VectorWriteError:
                    logger.warning("Unpublished vectors retained until next replacement or deletion")
            shutil.rmtree(staged.parent, ignore_errors=True)
            if isinstance(exc, (HTTPException, VectorWriteError)):
                raise
            if isinstance(exc, DocumentLimitError):
                raise HTTPException(422, str(exc)) from exc
            if isinstance(exc, DocumentProcessingTimeout):
                raise HTTPException(408, str(exc)) from exc
            raise HTTPException(500, "Document processing failed.") from exc

        # Publication is the commit point. Old versions are now invisible, even
        # if Qdrant times out during cleanup. The next write retries cleanup.
        try:
            store.discard_versions(directory.name, filename, version, keep=True)
            _remove_legacy(directory, filename)
            for old in staged.parent.parent.iterdir():
                if old != staged.parent and old.is_dir():
                    shutil.rmtree(old)
        except (VectorWriteError, OSError):
            logger.warning("Obsolete document cleanup pending")
        return {
            "filename": filename,
            "num_chunks": len(chunks),
            "file_size_kb": round(size / 1024, 1),
            "message": f"Successfully parsed and indexed {len(chunks)} chunks into Qdrant.",
        }


def remove_file(directory: Path, filename: str, store: VectorStore, authorize):
    with session_write(directory, authorize):
        count = store.remove_file(directory.name, filename)
        if directory.exists():
            versions = active_versions(directory)
            if versions.pop(filename, None):
                publish_versions(directory, versions)
            _remove_legacy(directory, filename)
            revisions = directory / "_versions" / filename
            if revisions.is_dir():
                shutil.rmtree(revisions)
        return {
            "message": f"Successfully removed file '{filename}' from session '{directory.name}'",
            "chunks_removed": count,
        }


def delete_session(directory: Path, store: VectorStore, authorize, owner_store, owner):
    with session_write(directory, authorize):
        store.delete_session(directory.name)
        if directory.exists():
            shutil.rmtree(directory)
        if owner_store is not None:
            owner_store.release(directory.name, owner)
        return {"message": f"Session {directory.name} and its files have been deleted."}
