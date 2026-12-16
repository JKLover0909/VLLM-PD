"""Pluggable tool registry; tools register through the ``@tool`` decorator."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable, Literal

from .schema import spec_schema


@dataclass
class ToolSpec:
    name: str
    description: str
    params: dict
    required: list[str]
    kind: Literal["read", "write"]
    fn: Callable


class ToolRegistry:
    def __init__(self):
        self.tools: dict[str, ToolSpec] = {}
        self.order: tuple[str, ...] | None = None

    def __contains__(self, name: str) -> bool:
        return name in self.tools

    def __len__(self) -> int:
        return len(self.tools)

    def __iter__(self):
        return iter(self.tools)

    def __getitem__(self, name: str) -> ToolSpec:
        return self.tools[name]

    def get(self, name: str, default=None):
        return self.tools.get(name, default)

    def keys(self):
        return self.tools.keys()

    def values(self):
        return self.tools.values()

    def items(self):
        return self.tools.items()

    def register(self, spec: ToolSpec) -> ToolSpec:
        self.tools[spec.name] = spec
        return spec

    def tool(self, name: str, description: str, params: dict | None = None,
             required: Iterable[str] | None = None, kind: str | None = None):
        """Decorator registering a function as a tool.

        ``kind`` defaults to ``"write"`` for ``propose_*`` names, otherwise ``"read"``.
        """
        def deco(fn: Callable) -> Callable:
            self.register(ToolSpec(
                name=name,
                description=description,
                params=params or {},
                required=list(required or []),
                kind=kind or ("write" if name.startswith("propose_") else "read"),
                fn=fn,
            ))
            return fn
        return deco

    def set_order(self, names: Iterable[str]) -> None:
        self.order = tuple(names)

    def names(self, kinds: tuple[str, ...] = ("read", "write")) -> list[str]:
        names = self.order if self.order is not None else tuple(self.tools)
        if self.order is not None:
            missing = set(self.tools) - set(self.order)
            assert not missing, f"Tools missing from registry order: {sorted(missing)}"
        return [n for n in names if n in self.tools and self.tools[n].kind in kinds]

    def schemas(self, kinds: tuple[str, ...] = ("read", "write")) -> list[dict]:
        return [spec_schema(self.tools[n]) for n in self.names(kinds)]


DEFAULT_REGISTRY = ToolRegistry()
tool = DEFAULT_REGISTRY.tool


def schemas(kinds: tuple[str, ...] = ("read", "write")) -> list[dict]:
    return DEFAULT_REGISTRY.schemas(kinds)
