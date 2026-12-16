"""Hệ thống đăng ký Tool cho Abnormal Agent."""
from __future__ import annotations

import inspect
from typing import Any, Callable

TOOLS: dict[str, dict[str, Any]] = {}


def tool(name: str, description: str, parameters: dict[str, Any] | None = None):
    """Decorator đăng ký tool cho LangGraph và LLM tool-calling."""
    def decorator(fn: Callable):
        params = parameters
        if params is None:
            sig = inspect.signature(fn)
            props = {}
            required = []
            for p_name, param in sig.parameters.items():
                if p_name in ("client", "kb", "ctx"):
                    continue
                p_type = "string"
                if param.annotation == int:
                    p_type = "integer"
                elif param.annotation == float:
                    p_type = "number"
                elif param.annotation == bool:
                    p_type = "boolean"
                elif param.annotation == dict:
                    p_type = "object"
                elif param.annotation == list:
                    p_type = "array"

                props[p_name] = {"type": p_type, "description": f"Tham số {p_name}"}
                if param.default == inspect.Parameter.empty:
                    required.append(p_name)
            params = {
                "type": "object",
                "properties": props,
                "required": required,
            }

        TOOLS[name] = {
            "name": name,
            "description": description,
            "parameters": params,
            "fn": fn,
        }
        return fn
    return decorator


def get_llm_tools_schema() -> list[dict[str, Any]]:
    """Trả về danh sách tool theo định dạng OpenAI Function Calling."""
    schemas = []
    for t in TOOLS.values():
        schemas.append({
            "type": "function",
            "function": {
                "name": t["name"],
                "description": t["description"],
                "parameters": t["parameters"],
            }
        })
    return schemas
