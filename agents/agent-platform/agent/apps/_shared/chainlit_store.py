"""Data layer Chainlit cho SQLite kèm LocalStorageClient lưu trữ file/element cục bộ.

Module dùng chung cho các domain applications (MSM, Abnormal, v.v.).
Không import domain config trực tiếp; yêu cầu `data_dir: Path` rõ ràng tại call site.
"""
from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any, Union

from chainlit.data.storage_clients.base import BaseStorageClient

# Union của bảng msm và abnormal:
# - Cột từ cả hai files
# - elements.autoPlay từ abnormal (INTEGER)
# - feedbacks.forId nullable (bỏ NOT NULL của abnormal)
# - feedbacks.threadId giữ nguyên (từ msm, fix bug của abnormal)
_TABLES: dict[str, dict[str, str]] = {
    "users": {
        "id": "TEXT PRIMARY KEY",
        "identifier": "TEXT NOT NULL",
        "createdAt": "TEXT",
        "metadata": "TEXT",
    },
    "threads": {
        "id": "TEXT PRIMARY KEY",
        "createdAt": "TEXT",
        "name": "TEXT",
        "userId": "TEXT",
        "userIdentifier": "TEXT",
        "tags": "TEXT",
        "metadata": "TEXT",
    },
    "steps": {
        "id": "TEXT PRIMARY KEY",
        "name": "TEXT",
        "type": "TEXT",
        "threadId": "TEXT",
        "parentId": "TEXT",
        "streaming": "INTEGER",
        "waitForAnswer": "INTEGER",
        "isError": "INTEGER",
        "metadata": "TEXT",
        "tags": "TEXT",
        "input": "TEXT",
        "output": "TEXT",
        "createdAt": "TEXT",
        "start": "TEXT",
        "end": "TEXT",
        "generation": "TEXT",
        "showInput": "INTEGER",
        "language": "TEXT",
        "command": "TEXT",
        "defaultOpen": "INTEGER",
        "autoCollapse": "INTEGER",
    },
    "elements": {
        "id": "TEXT PRIMARY KEY",
        "threadId": "TEXT",
        "type": "TEXT",
        "chainlitKey": "TEXT",
        "url": "TEXT",
        "objectKey": "TEXT",
        "name": "TEXT",
        "display": "TEXT",
        "size": "TEXT",
        "language": "TEXT",
        "page": "INTEGER",
        "autoPlay": "INTEGER",
        "forId": "TEXT",
        "mime": "TEXT",
        "props": "TEXT",
    },
    "feedbacks": {
        "id": "TEXT PRIMARY KEY",
        "forId": "TEXT",
        "threadId": "TEXT",  # Chainlit 2.12 Feedback có threadId — thiếu cột thì upsert lỗi, on_feedback không chạy
        "value": "INTEGER",
        "comment": "TEXT",
    },
}

_INDEXES: list[tuple[str, str, str]] = [
    ("threads_user_id_idx", "threads", '"userId"'),
    ("idx_threads_userId", "threads", '"userId"'),
    ("steps_thread_id_idx", "steps", '"threadId"'),
    ("idx_steps_threadId", "steps", '"threadId"'),
    ("elements_thread_id_idx", "elements", '"threadId"'),
    ("idx_elements_threadId", "elements", '"threadId"'),
    ("idx_feedbacks_forId", "feedbacks", '"forId"'),
]

_ALLOWED_PREFIXES = ("sqlite+aiosqlite:///", "sqlite:///")


def ensure_sqlite_schema(url: str) -> None:
    """Tạo bảng nếu chưa có và bổ sung cột thiếu cho DB cũ (an toàn chạy lại)."""
    if not any(url.startswith(prefix) for prefix in _ALLOWED_PREFIXES):
        raise ValueError(f"URL không phải sqlite URL hợp lệ ({_ALLOWED_PREFIXES}): {url}")

    path_str = url
    for prefix in _ALLOWED_PREFIXES:
        if path_str.startswith(prefix):
            path_str = path_str[len(prefix):]
            break

    db_path = Path(path_str)
    if db_path.parent and str(db_path.parent) not in ("", "."):
        db_path.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(str(db_path) if str(db_path) else ":memory:")
    try:
        for table, columns in _TABLES.items():
            defs = ", ".join(f'"{col}" {typ}' for col, typ in columns.items())
            conn.execute(f'CREATE TABLE IF NOT EXISTS "{table}" ({defs})')
            existing = {row[1] for row in conn.execute(f'PRAGMA table_info("{table}")')}
            for col, typ in columns.items():
                if col not in existing and "PRIMARY KEY" not in typ:
                    conn.execute(f'ALTER TABLE "{table}" ADD COLUMN "{col}" {typ}')
        for index_name, table, column in _INDEXES:
            conn.execute(f'CREATE INDEX IF NOT EXISTS "{index_name}" ON "{table}" ({column})')
        conn.commit()
    finally:
        conn.close()


class LocalStorageClient(BaseStorageClient):
    """Lưu trữ element/file cục bộ trong thư mục files thay vì yêu cầu S3/Azure blob."""

    def __init__(self, base_dir: Path | str):
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)

    async def upload_file(
        self,
        object_key: str,
        data: Union[bytes, str],
        mime: str = "application/octet-stream",
        overwrite: bool = True,
        content_disposition: str | None = None,
    ) -> dict[str, Any]:
        target = self.base_dir / object_key
        target.parent.mkdir(parents=True, exist_ok=True)
        content = data.encode("utf-8") if isinstance(data, str) else data
        target.write_bytes(content)
        return {"object_key": object_key, "url": str(target)}

    async def delete_file(self, object_key: str) -> bool:
        target = self.base_dir / object_key
        try:
            target.unlink(missing_ok=True)
            return True
        except Exception:
            return False

    async def get_read_url(self, object_key: str) -> str:
        target = self.base_dir / object_key
        return str(target)

    async def close(self) -> None:
        pass


def build_data_layer(
    storage_provider: BaseStorageClient | None = None,
    *,
    data_dir: Path,
    base_dir: Path | None = None,
):
    """SQLAlchemyDataLayer trên `<data_dir>/chainlit.sqlite` (schema tạo trước)."""
    data_dir_path = Path(data_dir)
    url = "sqlite+aiosqlite:///" + str(data_dir_path / "chainlit.sqlite")
    ensure_sqlite_schema(url)
    from chainlit.data.sql_alchemy import SQLAlchemyDataLayer

    files_dir = Path(base_dir) if base_dir is not None else data_dir_path / "files"
    provider = storage_provider or LocalStorageClient(files_dir)
    return SQLAlchemyDataLayer(conninfo=url, storage_provider=provider)
