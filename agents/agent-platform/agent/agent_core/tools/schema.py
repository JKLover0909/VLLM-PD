"""OpenAI/Ollama-style function schema generation."""
from __future__ import annotations

from typing import Any


def function_schema(name: str, description: str, params: dict | None = None,
                    required: list[str] | None = None) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": params or {},
                "required": list(required or []),
            },
        },
    }


def spec_schema(spec: Any) -> dict[str, Any]:
    """Build a function schema from any object exposing name/description/params/required."""
    return function_schema(spec.name, spec.description, spec.params, spec.required)
