"""Tool registry for the 5M1E Agent."""
from __future__ import annotations

import inspect
from typing import Any, Callable

TOOLS: dict[str, dict[str, Any]] = {}


def tool(name: str, description: str, parameters: dict[str, Any] | None = None,
         hidden: bool = False):
    """Register a tool. ``hidden=True`` keeps it out of the LLM schema (design rev2: deterministic
    intents route it; the schema budget and ``test_tool_schema_has_the_read_only_tools`` stay fixed).
    Hidden tools still execute via ``TOOLS`` when a nudge or a planned call names them."""
    def decorator(fn: Callable):
        params = parameters
        if params is None:
            sig = inspect.signature(fn)
            props: dict[str, Any] = {}
            required: list[str] = []
            for p_name, param in sig.parameters.items():
                if p_name in ("client", "ctx", "kb", "catalog"):
                    # injected by the graph / resolved inside the tool, never model-set
                    continue
                p_type = "string"
                if param.annotation in (int, "int"):
                    p_type = "integer"
                elif param.annotation in (float, "float"):
                    p_type = "number"
                elif param.annotation in (bool, "bool"):
                    p_type = "boolean"
                elif param.annotation in (dict, "dict"):
                    p_type = "object"
                elif param.annotation in (list, "list"):
                    p_type = "array"
                props[p_name] = {"type": p_type, "description": f"Tham số {p_name}"}
                if param.default is inspect.Parameter.empty:
                    required.append(p_name)
            params = {"type": "object", "properties": props, "required": required}

        TOOLS[name] = {
            "name": name,
            "description": description,
            "parameters": params,
            "fn": fn,
            "hidden": hidden,
        }
        return fn
    return decorator


def get_llm_tools_schema() -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": item["name"],
                "description": item["description"],
                "parameters": item["parameters"],
            },
        }
        for item in TOOLS.values() if not item.get("hidden")
    ]
