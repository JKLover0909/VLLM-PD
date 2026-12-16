"""Register the 5M1E tools on import."""
from . import form_meta, guide, insight, lookup, search_bar  # noqa: F401
from .registry import TOOLS, get_llm_tools_schema, tool

__all__ = ["TOOLS", "get_llm_tools_schema", "tool"]
