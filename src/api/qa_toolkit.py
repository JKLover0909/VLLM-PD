"""Shared adapter layer: vendored QA tool implementations -> Work ToolResult.

One ``DomainToolkitSpec`` per QA domain (Abnormal first; 5M1E/MSM later).
The vendored snapshot under ``agents/agent-platform/agent`` stays read-only
and is only imported from (same mechanism as ``src/api/work_mms.py``): its
tool registry supplies schemas and implementations, the upstream read-only
client supplies data, and this module maps everything onto Work's
``ToolResult`` with a system-wide scope label. Meibook never forwards the
caller's identity upstream, so every number is system-wide (``scope=system``)
and per-user questions must be deflected to the source system via the
``*_open_in_source`` deep link instead of answered from this data.

Error discipline (plan Review Focus #4): upstream error dicts and exceptions
never become VERIFIED and never leak internal details to the model/UI — only
fixed status labels and messages.
"""

from __future__ import annotations

import asyncio
import importlib
import json
import os
import sys
import types
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from src.api.work_agent import Backend, Context, Tool, ToolResult

_AGENT_ROOT = (
    Path(__file__).resolve().parents[2]
    / "agents" / "agent-platform" / "agent"
)
if str(_AGENT_ROOT) not in sys.path:
    sys.path.insert(0, str(_AGENT_ROOT))

QA_TOOL_TIMEOUT = 30.0
MAX_RESULT_CHARS = 12000

# Upstream error codes meaning "source not reachable/authorized right now";
# anything else in an upstream ``error`` field is a hard invalid result.
_UNAVAILABLE_CODES = frozenset({"UNAVAILABLE", "TIMEOUT", "AUTH", "UPSTREAM"})


# --- vendored import machinery ----------------------------------------------

class _StubPlaceholder:
    """Permissive stand-in for an attribute of a stubbed heavy module."""

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return None

    def __getitem__(self, key: Any) -> Any:
        return self


class _StubModule(types.ModuleType):
    """Module stub: every non-dunder attribute resolves to a placeholder.

    ``__path__ = []`` makes the stub an *empty package*: importing one of its
    submodules fails cleanly with ``ModuleNotFoundError`` (carrying the child
    name) instead of ``AttributeError``, so the retry loop in
    ``_import_vendored`` discovers the missing chain one name per round.
    """

    def __init__(self, name: str) -> None:
        super().__init__(name)
        self.__path__: list[str] = []

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        return _StubPlaceholder()


# Heavy top-level packages the vendored ``domain.abnormal`` package init pulls
# in through its service/graph layer, while the read-only tool chain never
# executes them. Environment reality (checked against the Dockerfile): the app
# container installs only the root requirements.txt, which has ``langgraph``
# but NOT ``langgraph-checkpoint-sqlite`` (that leaf is pinned only in the
# vendored agent's own requirements.txt), so ``service.py`` raises
# ``ModuleNotFoundError("langgraph.checkpoint.sqlite")`` there; in a minimal
# environment (e.g. the SDD test venv) the whole package is absent.
# Plan-approved fallback: stub the EXACT missing name in ``sys.modules``
# (``setdefault`` — never over a real module) and let the retry loop discover
# each next missing name. Real submodules are never shadowed: only names that
# actually failed to import are stubbed, so later importers (e.g.
# ``src/agent/graph.py`` importing ``langgraph.graph``) still get real code.
# If a new heavy dep appears in the vendored chain, add its top-level name here.
_HEAVY_STUB_TOPS = frozenset({"langgraph"})

# The venv chain needs five stubbed names (langgraph, .checkpoint,
# .checkpoint.sqlite, .graph, .runtime) plus one successful attempt, so six
# rounds; the container chain needs only the single missing leaf.
_MAX_STUB_ROUNDS = 6


def _install_stub(name: str) -> None:
    sys.modules.setdefault(name, _StubModule(name))


def _import_vendored(module_name: str) -> Any:
    """Import a vendored module, stubbing whitelisted heavy deps by exact name.

    Only the exact ``ModuleNotFoundError.name`` is stubbed (gated on its
    top-level package being whitelisted); anything else re-raises unchanged.
    """
    last: ModuleNotFoundError | None = None
    for _ in range(_MAX_STUB_ROUNDS):
        try:
            return importlib.import_module(module_name)
        except ModuleNotFoundError as exc:
            missing = exc.name or ""
            if missing.split(".", 1)[0] not in _HEAVY_STUB_TOPS:
                raise
            last = exc
            _install_stub(missing)
    raise last  # the loop always assigns ``last`` before exhausting rounds


def _load_registry(spec: "DomainToolkitSpec") -> dict[str, dict[str, Any]]:
    module = _import_vendored(spec.tools_module)
    return dict(getattr(module, "TOOLS", {}))


# --- spec --------------------------------------------------------------------

@dataclass(frozen=True)
class DomainToolkitSpec:
    """Static description of one QA domain behind the Work tool surface."""

    key: str                                  # source_scope label, e.g. "abnormal"
    prefix: str                               # Work tool name prefix, e.g. "abn_"
    title: str                                # display title in sources/errors
    scope_note: str                           # fixed system-wide scope label
    tools_module: str                         # vendored module with the TOOLS registry
    allow: tuple[str, ...]                    # read-only vendored tool allowlist
    env_required: tuple[str, ...]             # env vars that must all be non-blank
    client_factory: Callable[[Mapping[str, str]], Any]


def _abnormal_client_factory(env: Mapping[str, str]) -> Any:
    """Build the read-only Abnormal service client from env values only.

    Fail closed on blank env (final review Minor #1): the vendored
    AbnormalClient falls back to hard-coded hosts/credentials
    (``domain/abnormal/client.py:37``) whenever a value is blank, so every
    required value is validated here first — blank-after-strip raises
    ``ValueError`` with a fixed message that never contains the env value.
    The backend gate (``configured()``) stops this earlier in production,
    but the factory must not rely on it (template for future 5M1E/MSM
    domains). The env names below are exactly ``ABNORMAL_SPEC.env_required``.
    """
    stripped: dict[str, str] = {}
    for name in ("QA_ABNORMAL_API_URL", "QA_ABNORMAL_USER", "QA_ABNORMAL_PASS"):
        value = (env.get(name) or "").strip()
        if not value:
            raise ValueError("QA_ABNORMAL_* must be set and non-blank")
        stripped[name] = value

    from domain.abnormal.readonly import readonly_abnormal_client

    return readonly_abnormal_client(
        username=stripped["QA_ABNORMAL_USER"],
        password=stripped["QA_ABNORMAL_PASS"],
        api_url=stripped["QA_ABNORMAL_API_URL"].rstrip("/"),
    )


ABNORMAL_SPEC = DomainToolkitSpec(
    key="abnormal",
    prefix="abn_",
    title="Abnormal · MES MKAC",
    scope_note="Dữ liệu toàn hệ thống từ MES; không phân quyền theo người dùng Meibook.",
    tools_module="domain.abnormal.tools",
    allow=(
        "search_reports",
        "get_report_detail",
        "get_statistics",
        "get_stuck_reports",
        "lookup_process",
    ),
    env_required=("QA_ABNORMAL_API_URL", "QA_ABNORMAL_USER", "QA_ABNORMAL_PASS"),
    client_factory=_abnormal_client_factory,
)


def configured(spec: DomainToolkitSpec, env: Mapping[str, str] | None = None) -> bool:
    """True when every required env var is present and non-blank."""
    source = os.environ if env is None else env
    return all((source.get(name) or "").strip() for name in spec.env_required)


# --- catalog ------------------------------------------------------------------

def tool_catalog(spec: DomainToolkitSpec) -> tuple[Tool, ...]:
    """Work schemas for the allow-listed vendored tools of ``spec``.

    Schemas are copied from the vendored registry and made strict
    (``additionalProperties=False``); the read-only snapshot is never mutated.
    Tools missing from the registry are skipped — the catalog test pins the
    expected count so vendored drift fails loudly in CI.
    """
    registry = _load_registry(spec)
    tools = []
    for name in spec.allow:
        entry = registry.get(name)
        if entry is None:
            continue
        schema = dict(entry["parameters"])
        schema["additionalProperties"] = False
        tools.append(Tool(
            name=f"{spec.prefix}{name}",
            description=f"{spec.title}: {entry['description']}",
            arg=None,
            guest_allowed=False,
            argument_schema=schema,
        ))
    return tuple(tools)


# --- result mapping ------------------------------------------------------------

def map_result(spec: DomainToolkitSpec, data: Any) -> ToolResult:
    """Map one vendored tool result onto Work's ToolResult.

    Review Focus #4: no error branch may become VERIFIED, and no branch may
    leak upstream error content; texts are fixed per status.
    """
    if not isinstance(data, dict):
        return ToolResult("Kết quả không hợp lệ.", status="ERROR")

    if "error" in data:
        code = data.get("error")
        if isinstance(code, str) and code in _UNAVAILABLE_CODES:
            return ToolResult(
                f"Không truy vấn được {spec.title}; không suy đoán dữ liệu.",
                status="UNAVAILABLE",
            )
        return ToolResult("Kết quả không hợp lệ.", status="ERROR")

    total = data.get("total")
    lists = [value for value in data.values() if isinstance(value, list)]
    empty_total = (
        isinstance(total, int) and not isinstance(total, bool) and total == 0
    )
    if empty_total or (lists and all(not value for value in lists)):
        return ToolResult(
            f"Không tìm thấy dữ liệu trong {spec.title}.", status="NOT_FOUND"
        )

    try:
        text = json.dumps(data, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        return ToolResult("Kết quả không hợp lệ.", status="ERROR")
    if len(text) > MAX_RESULT_CHARS:
        text = text[:MAX_RESULT_CHARS] + "… (đã rút gọn)"
    return ToolResult(
        text=text,
        sources=[{
            "title": spec.title,
            "type": "database",
            "source_scope": spec.key,
            "preview": text[:200],
        }],
        details={"scope": "system", "scope_note": spec.scope_note},
        status="VERIFIED",
    )


# --- backends -------------------------------------------------------------------

def _registry_backend(spec: DomainToolkitSpec, upstream_name: str) -> Backend:
    """Async backend for one allow-listed vendored tool.

    ``ctx`` is intentionally unused: the caller's identity is never forwarded
    upstream, so every tool call is system-wide.
    """

    async def run(args: dict, ctx: Context) -> ToolResult:
        if not configured(spec):
            return ToolResult(
                f"Nguồn dữ liệu {spec.title} chưa được cấu hình.",
                status="UNAVAILABLE",
            )
        entry = _load_registry(spec).get(upstream_name)
        if entry is None:
            return ToolResult("Công cụ không hợp lệ.", status="ERROR")
        try:
            client = spec.client_factory(os.environ)
            data = await asyncio.wait_for(
                asyncio.to_thread(entry["fn"], client, **args),
                QA_TOOL_TIMEOUT,
            )
        except Exception:  # never leak upstream failure details (Review Focus #4)
            return ToolResult(
                f"Không truy vấn được {spec.title}; không suy đoán dữ liệu.",
                status="UNAVAILABLE",
            )
        return map_result(spec, data)

    return run


def _open_in_source_tool(spec: DomainToolkitSpec) -> Tool:
    """Meibook-side deep link back to the source system (not a vendored tool).

    Per-user questions cannot be answered from system-wide data; this tool
    gives the model a safe redirect instead of a guess. The link wording is
    Abnormal-specific; generalize it when 5M1E/MSM land.
    """
    return Tool(
        name=f"{spec.prefix}open_in_source",
        description=(
            "Tạo liên kết mở trực tiếp một phiếu bất thường trên MES web để "
            "người dùng theo dõi hoặc xử lý trên hệ thống gốc. Dùng khi câu hỏi "
            "mang tính cá nhân hoặc người dùng muốn thao tác trên hệ thống gốc; "
            "không dùng công cụ này để lấy số liệu."
        ),
        arg=None,
        guest_allowed=False,
        argument_schema={
            "type": "object",
            "properties": {
                "form_id": {
                    "type": "string",
                    "description": (
                        "Mã báo cáo bất thường "
                        "(ví dụ: Q0202-06-20261027-0007)"
                    ),
                },
            },
            "required": ["form_id"],
            "additionalProperties": False,
        },
    )


def _open_in_source_backend(spec: DomainToolkitSpec) -> Backend:
    """Build the source-system deep link locally; never touches the network."""

    async def run(args: dict, ctx: Context) -> ToolResult:
        form_id = args.get("form_id")
        if (
            not isinstance(form_id, str)
            or not form_id.strip()
            or len(form_id.strip()) > 64
        ):
            return ToolResult("Tham số không hợp lệ.", status="ERROR")
        try:
            from domain.abnormal.models import make_direct_url

            url = make_direct_url(form_id.strip())
        except Exception:
            return ToolResult(
                f"Không tạo được liên kết {spec.title}.", status="UNAVAILABLE"
            )
        return ToolResult(
            text=url,
            status="VERIFIED",
            details={"scope": "system", "scope_note": spec.scope_note},
        )

    return run


def build_backends(spec: DomainToolkitSpec) -> dict[str, Backend]:
    """Async backends for every Work tool of ``spec`` (vendored + extras).

    Upstream calls run in a worker thread under ``QA_TOOL_TIMEOUT`` so the
    event loop is never blocked; every failure path returns a fixed
    UNAVAILABLE message.
    """
    backends: dict[str, Backend] = {}
    for name in spec.allow:
        backends[f"{spec.prefix}{name}"] = _registry_backend(spec, name)
    if spec.key == "abnormal":
        # Abnormal-only extra: per-user questions must be deflected to the
        # source system with a deep link, not answered from system-wide data.
        backends[f"{spec.prefix}open_in_source"] = _open_in_source_backend(spec)
    return backends


ABNORMAL_TOOLS: tuple[Tool, ...] = (
    *tool_catalog(ABNORMAL_SPEC),
    _open_in_source_tool(ABNORMAL_SPEC),
)


# --- Work wiring ------------------------------------------------------------------

def register_abnormal_tools(
    work: Any,
    *,
    enabled: bool,
    env: Mapping[str, str] | None = None,
) -> dict[str, Backend]:
    """Wire the Abnormal QA tools into a Work-agent-like ``work`` module.

    ``work`` is injected (production passes ``src.api.work_agent``; tests pass
    a duck-typed fake) so the wiring is exercisable without importing the
    app. Returns ``{}`` and registers nothing when ``enabled`` is False or
    the required env is missing — the caller merges the result into
    ``work.configure(backends=...)`` unconditionally.

    The caller must invoke this BEFORE ``work.configure``: configure
    replaces the whole backend map, so the QA backends have to be part of
    that same merge. (The tool registration itself is independent of
    configure, which only touches ``_backends``.)
    """
    if not enabled or not configured(ABNORMAL_SPEC, env):
        return {}
    work.register_tools(ABNORMAL_TOOLS)
    return build_backends(ABNORMAL_SPEC)
