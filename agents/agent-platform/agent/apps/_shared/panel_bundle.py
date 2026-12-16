"""Ghép panel dùng chung + panel domain thành một bundle JS duy nhất."""
from __future__ import annotations

from pathlib import Path


def read_panel_bundle(*paths: Path) -> str:
    """Đọc các file theo thứ tự truyền vào (base trước, domain sau) và nối bằng newline."""
    return "\n".join(Path(p).read_text(encoding="utf-8") for p in paths)
