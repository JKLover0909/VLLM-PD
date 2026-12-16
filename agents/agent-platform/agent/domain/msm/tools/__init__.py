"""Bộ tool cho LLM: đọc gọi ngay; ghi chỉ soạn PendingAction chờ người xác nhận."""
from __future__ import annotations

from . import insight_tools, lookup, read, registry, selection, ui, write  # noqa: F401 — đăng ký tool ở đây
from .registry import ORDER, REGISTRY, ToolSpec, schemas, tool

SCHEMAS = schemas()
WRITE_TOOLS = {s.name for s in REGISTRY.values() if s.kind == "write"}

__all__ = ["Toolbox", "audit", "toolbox", "SCHEMAS", "WRITE_TOOLS", "ORDER", "REGISTRY",
           "ToolSpec", "schemas", "tool", "selection"]


def __getattr__(name):
    """Import the toolbox lazily: it depends on this package's registry."""
    if name in ("Toolbox", "audit", "toolbox"):
        from .. import toolbox as _toolbox
        return _toolbox if name == "toolbox" else getattr(_toolbox, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
