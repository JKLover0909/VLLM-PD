"""Atomic visibility for private Research documents and their Qdrant points."""

import json
import os
from pathlib import Path
from uuid import UUID

from qdrant_client.http import models


def active_versions(session_dir: Path) -> dict[str, str]:
    try:
        data = json.loads((session_dir / ".active.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    return {name: UUID(version).hex for name, version in data.items()}


def publish_versions(session_dir: Path, versions: dict[str, str]) -> None:
    # The writer holds the session lock. Readers see either complete snapshot.
    pending = session_dir / ".active.tmp"
    pending.write_text(json.dumps(versions), encoding="utf-8")
    os.replace(pending, session_dir / ".active.json")


def document_path(session_dir: Path, filename: str, versions: dict[str, str]) -> Path:
    version = versions.get(filename)
    if version:
        return session_dir / "_versions" / filename / version / filename
    return session_dir / filename


def visible_uploads(versions: dict[str, str]):
    """Include legacy documents until the first successful replacement."""
    legacy = models.IsEmptyCondition(is_empty=models.PayloadField(key="upload_version"))
    if not versions:
        return legacy
    return models.Filter(should=[
        models.FieldCondition(key="upload_version", match=models.MatchAny(any=list(versions.values()))),
        models.Filter(
            must=[legacy],
            must_not=[models.FieldCondition(key="source_file", match=models.MatchAny(any=list(versions)))],
        ),
    ])
