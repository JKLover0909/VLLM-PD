"""Shared adapter layer: vendored QA tool implementations -> Work ToolResult.

One ``DomainToolkitSpec`` per QA domain (Abnormal, 5M1E, MSM, SPC). SPC is
Meibook's own code (``src/integrations/spc``), not part of the vendored snapshot.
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
import inspect
import json
import os
import sys
import threading
import types
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from src.api.work_agent import Backend, Context, Tool, ToolResult
from src.integrations.spc.tools import TOOLS as _SPC_REGISTRY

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
# Wave 2 adds the two vendored codes that mean "source down right now": the
# MSM insight tools report ORACLE_UNAVAILABLE when their data source fails
# (Meibook reaches them only through the QA-ETL API fetcher — see
# ``_msm_api_fetcher``), and the 5M1E catalog tools report catalog_unavailable
# (``domain/fivem1e/tools/insight.py:77``).
_UNAVAILABLE_CODES = frozenset({
    "UNAVAILABLE", "TIMEOUT", "AUTH", "UPSTREAM",
    "ORACLE_UNAVAILABLE", "catalog_unavailable",
})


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
# ``oracledb`` joins the whitelist for the MSM domain: importing
# ``domain.msm.tools`` pulls in ``insight_tools`` → ``domain.msm.insight.
# oracle_views``, whose module-level ``import oracledb`` is absent from both
# the app image and the test venv. The read-only MSM chain never connects to
# Oracle (Meibook insight calls go through the QA-ETL API only), so the stub
# only has to survive the import.
# Plan-approved fallback: stub the EXACT missing name in ``sys.modules``
# (``setdefault`` — never over a real module) and let the retry loop discover
# each next missing name. Real submodules are never shadowed: only names that
# actually failed to import are stubbed, so later importers (e.g.
# ``src/agent/graph.py`` importing ``langgraph.graph``) still get real code.
# If a new heavy dep appears in the vendored chain, add its top-level name here.
_HEAVY_STUB_TOPS = frozenset({"langgraph", "oracledb"})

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
    """Normalized ``{name: entry}`` registry for ``spec``.

    Reads ``spec.registry_attr`` from the vendored module; when
    ``spec.normalize_entry`` is set, every entry goes through it and entries
    it rejects (``None``) are dropped (e.g. MSM write tools).
    """
    module = _import_vendored(spec.tools_module)
    raw = getattr(module, spec.registry_attr, {})
    if spec.normalize_entry is None:
        return dict(raw)
    registry: dict[str, dict[str, Any]] = {}
    for name, entry in raw.items():
        normalized = spec.normalize_entry(entry)
        if normalized is None:
            continue
        registry[name] = normalized
    return registry


# --- client cache ---------------------------------------------------------------

# Review Focus #4: one upstream sign-in per env generation, not per tool call.
# Key = (spec.key, client tag); value = (fingerprint of the stripped env values
# the factory reads, client). The lock guards the dict only — building runs
# outside it because sign-in is a network call; a concurrent rebuild simply
# overwrites, which the upstream sign-in cap tolerates.
_CLIENT_CACHE: dict[tuple, tuple[tuple[str, ...], Any]] = {}
_CLIENT_LOCK = threading.Lock()


def _get_cached_client(
    cache_key: tuple,
    fingerprint: tuple[str, ...],
    build: Callable[[], Any],
) -> Any:
    """Return the client cached for ``cache_key``, rebuilding only on env change."""
    with _CLIENT_LOCK:
        cached = _CLIENT_CACHE.get(cache_key)
    if cached is not None and cached[0] == fingerprint:
        return cached[1]
    client = build()  # outside the lock: sign-in is a network call
    with _CLIENT_LOCK:
        _CLIENT_CACHE[cache_key] = (fingerprint, client)
    return client


# --- spec --------------------------------------------------------------------

@dataclass(frozen=True)
class DomainToolkitSpec:
    """Static description of one QA domain behind the Work tool surface."""

    key: str                                  # source_scope label, e.g. "abnormal"
    prefix: str                               # Work tool name prefix, e.g. "abn_"
    title: str                                # display title in sources/errors
    scope_note: str                           # fixed system-wide scope label
    tools_module: str                         # vendored module with the tool registry
    allow: tuple[str, ...]                    # read-only vendored tool allowlist
    env_required: tuple[str, ...]             # env vars that must all be non-blank
    client_factory: Callable[[Mapping[str, str], str], Any]  # (env, tool name) -> client
    registry_attr: str = "TOOLS"              # module attribute holding the registry
    normalize_entry: Callable[[Any], dict | None] | None = None  # raw entry -> adapter shape; None -> passthrough
    optional_tools: Mapping[str, tuple[str, ...]] = field(default_factory=dict)  # tool -> env vars gating it
    scope_note_overrides: Mapping[str, str] = field(default_factory=dict)        # tool -> scope note override
    extra_kwargs: Callable[[Mapping[str, str], str], dict] | None = None         # (env, tool) -> extra fn kwargs


def _abnormal_client_factory(env: Mapping[str, str], tool_name: str) -> Any:
    """Build the read-only Abnormal service client from env values only.

    ``tool_name`` is unused: Abnormal has a single client shape; the
    per-tool signature exists for the 5M1E/MSM factories (catalog vs.
    report API client).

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

    def build() -> Any:
        from domain.abnormal.readonly import readonly_abnormal_client

        return readonly_abnormal_client(
            username=stripped["QA_ABNORMAL_USER"],
            password=stripped["QA_ABNORMAL_PASS"],
            api_url=stripped["QA_ABNORMAL_API_URL"].rstrip("/"),
        )

    return _get_cached_client(
        ("abnormal", "abnormal"),
        (
            stripped["QA_ABNORMAL_API_URL"],
            stripped["QA_ABNORMAL_USER"],
            stripped["QA_ABNORMAL_PASS"],
        ),
        build,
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


# The five 5M1E tools that read the QA-ETL catalog mart instead of the report
# API; they are gated on FIVEM1E_CATALOG_API_KEY (Review Focus #5) and carry a
# catalog-specific scope note (plan: "Quy ước đặt tên/chuỗi cố định").
_FIVEM1E_CATALOG_TOOLS = (
    "get_division_workload",
    "get_stale_reports",
    "get_bottleneck_steps",
    "get_step_info",
    "get_volume_trend",
)

_FIVEM1E_CATALOG_SCOPE_NOTE = (
    "Số liệu tổng hợp toàn hệ thống từ mart 5M1E (QA-ETL catalog), kèm as_of; "
    "không phân quyền theo người dùng Meibook."
)


def _fivem1e_client_factory(env: Mapping[str, str], tool_name: str) -> Any:
    """Build the 5M1E client for ``tool_name`` from env values only.

    Fail-closed template as Abnormal: blank-after-strip raises a fixed
    ``ValueError`` that never contains the env value. ``search_guide`` gets
    the local GuideKB (tag ``f5-kb``); catalog tools go through the QA-ETL
    catalog API (tag ``f5-catalog``); every other tool uses the report API
    client (tag ``f5-web``), capped at 480 rows (design §3.1:
    ``page_size=240`` × ``max_pages=2``).
    """
    stripped: dict[str, str] = {}
    for name in ("QA_FIVEM1E_API_URL", "QA_FIVEM1E_USER", "QA_FIVEM1E_PASS"):
        value = (env.get(name) or "").strip()
        if not value:
            raise ValueError("QA_FIVEM1E_* must be set and non-blank")
        stripped[name] = value

    if tool_name == "search_guide":
        # By design the guide search reads the local user-guide KB, not the
        # report API; the backend injects the GuideKB under the fn's ``kb``
        # param. GuideKB is eager and cheap; a missing KB root degrades to
        # honest empty hits (vendored behaviour, not "fixed" here).
        def build() -> Any:
            kb_mod = _import_vendored("domain.fivem1e.kb_guide")
            return kb_mod.GuideKB()

        return _get_cached_client(
            ("fivem1e", "f5-kb"),
            (
                stripped["QA_FIVEM1E_API_URL"],
                stripped["QA_FIVEM1E_USER"],
                stripped["QA_FIVEM1E_PASS"],
            ),
            build,
        )

    if tool_name in _FIVEM1E_CATALOG_TOOLS:
        api_key = (env.get("FIVEM1E_CATALOG_API_KEY") or "").strip()
        if not api_key:
            raise ValueError("FIVEM1E_CATALOG_API_KEY must be set and non-blank")
        catalog_url = (env.get("FIVEM1E_CATALOG_URL") or "").strip()

        def build() -> Any:
            from domain.fivem1e.catalog import CatalogClient

            return CatalogClient(
                base_url=(catalog_url or None),
                api_key=api_key,
            )

        return _get_cached_client(
            ("fivem1e", "f5-catalog"),
            (
                stripped["QA_FIVEM1E_API_URL"],
                stripped["QA_FIVEM1E_USER"],
                stripped["QA_FIVEM1E_PASS"],
                api_key,
                catalog_url,
            ),
            build,
        )

    def build() -> Any:
        from domain.fivem1e.client import Fivem1eClient

        return Fivem1eClient(
            username=stripped["QA_FIVEM1E_USER"],
            password=stripped["QA_FIVEM1E_PASS"],
            api_url=stripped["QA_FIVEM1E_API_URL"].rstrip("/"),
            page_size=240,
            max_pages=2,
        )

    return _get_cached_client(
        ("fivem1e", "f5-web"),
        (
            stripped["QA_FIVEM1E_API_URL"],
            stripped["QA_FIVEM1E_USER"],
            stripped["QA_FIVEM1E_PASS"],
        ),
        build,
    )


FIVEM1E_SPEC = DomainToolkitSpec(
    key="fivem1e",
    prefix="f5_",
    title="5M1E · MES MKAC",
    scope_note="Dữ liệu 5M1E toàn hệ thống (báo cáo thay đổi); không phân quyền theo người dùng Meibook.",
    tools_module="domain.fivem1e.tools",
    allow=(
        "search_reports",
        "get_report_detail",
        "get_report_timeline",
        "list_reports",
        "list_reports_by_step",
        "count_reports",
        "get_overview",
        "lookup_department",
        "lookup_change_type",
        "get_report_codes",
        "find_similar_report",
        "summarize_report",
        "compare_reports",
        "search_guide",
        "search_by_field",
        "explain_field",
        "get_division_workload",
        "get_stale_reports",
        "get_bottleneck_steps",
        "get_step_info",
        "get_volume_trend",
    ),
    env_required=("QA_FIVEM1E_API_URL", "QA_FIVEM1E_USER", "QA_FIVEM1E_PASS"),
    client_factory=_fivem1e_client_factory,
    optional_tools={
        name: ("FIVEM1E_CATALOG_API_KEY",) for name in _FIVEM1E_CATALOG_TOOLS
    },
    scope_note_overrides={
        name: _FIVEM1E_CATALOG_SCOPE_NOTE for name in _FIVEM1E_CATALOG_TOOLS
    },
)


def _msm_normalize_entry(entry: Any) -> dict[str, Any] | None:
    """Normalize a vendored MSM ``ToolSpec`` onto the adapter entry shape.

    Write specs are dropped (``None``): the Work surface is read-only. The
    parameters schema mirrors ``domain/msm/tools/registry.py`` ``_fn``.
    """
    if entry.kind != "read":
        return None
    return {
        "description": entry.description,
        "parameters": {
            "type": "object",
            "properties": entry.params or {},
            "required": entry.required or [],
        },
        "fn": entry.fn,
    }


def _msm_client_factory(env: Mapping[str, str], tool_name: str) -> Any:
    """Build the read-only MSM Toolbox from env values only.

    Fail-closed template as Abnormal: blank-after-strip raises a fixed
    ``ValueError`` that never contains the env value. ``tool_name`` is
    unused — every MSM tool shares one Toolbox. The default KB guards
    ``root.exists()`` (``domain/msm/kb.py``), so a missing KB directory
    stays harmless.
    """
    stripped: dict[str, str] = {}
    for name in ("MSM_USER", "MSM_PASSWORD"):
        value = (env.get(name) or "").strip()
        if not value:
            raise ValueError("MSM_USER/MSM_PASSWORD must be set and non-blank")
        stripped[name] = value

    def build() -> Any:
        readonly_mod = _import_vendored("domain.msm.readonly")
        toolbox_mod = _import_vendored("domain.msm.toolbox")
        return toolbox_mod.Toolbox(
            readonly_mod.readonly_msm_client(
                stripped["MSM_USER"], stripped["MSM_PASSWORD"]
            )
        )

    return _get_cached_client(
        ("msm", "msm-tb"),
        (stripped["MSM_USER"], stripped["MSM_PASSWORD"]),
        build,
    )


# The three MSM insight tools read the QA-ETL Views API through the vendored
# ``_fetcher`` hook (``domain/msm/tools/insight_tools.py:15,30,52``). Without
# the hook they fall back to ``oracle_views.fetch_all_views`` — the Oracle
# path Meibook must never take (Review Focus #3), so ``MSM_SPEC.extra_kwargs``
# always injects one.
_MSM_INSIGHT_TOOLS = (
    "get_executive_report",
    "get_urgent_actions",
    "get_workload_forecast",
)


def _msm_api_fetcher(env: Mapping[str, str]) -> Callable[[], dict]:
    """API-only fetcher for the MSM insight tools; never the Oracle path.

    Blank ``MSM_VIEW_API_KEY`` raises a fixed ``ValueError`` before any client
    is built (the backend maps it to the fixed UNAVAILABLE message). Otherwise
    the vendored ``ViewApiClient.fetch_all_views`` bound method is returned —
    its own TTL cache serves bursts; ``base_url`` falls back to the vendored
    config when the env is unset.
    """
    api_key = (env.get("MSM_VIEW_API_KEY") or "").strip()
    if not api_key:
        raise ValueError("MSM_VIEW_API_KEY must be set and non-blank")
    view_api = _import_vendored("domain.msm.insight.view_api")
    client = view_api.ViewApiClient(
        base_url=((env.get("MSM_VIEW_API_URL") or "").strip() or None),
        api_key=api_key,
    )
    return client.fetch_all_views


MSM_SPEC = DomainToolkitSpec(
    key="msm",
    prefix="msm_",
    title="MSM · Thiết bị đo MES MKAC",
    scope_note="Dữ liệu thiết bị đo MSM toàn hệ thống; không phân quyền theo người dùng Meibook.",
    tools_module="domain.msm.tools",
    registry_attr="REGISTRY",
    normalize_entry=_msm_normalize_entry,
    allow=(
        "get_overview",
        "search_machines",
        "get_machine_detail",
        "get_msa_plan",
        "find_person",
        "get_stuck_items",
        "compare_groups",
        "get_executive_report",
        "get_urgent_actions",
        "get_workload_forecast",
    ),
    env_required=("MSM_USER", "MSM_PASSWORD"),
    client_factory=_msm_client_factory,
    optional_tools={
        name: ("MSM_VIEW_API_KEY",) for name in _MSM_INSIGHT_TOOLS
    },
    extra_kwargs=lambda env, tool_name: (
        {"_fetcher": _msm_api_fetcher(env)}
        if tool_name in _MSM_INSIGHT_TOOLS
        else {}
    ),
)


def _spc_client_factory(env: Mapping[str, str], tool_name: str) -> Any:
    """Build the read-only SPC client; ``tool_name`` is unused (one client).

    Same fail-closed rule as Abnormal. The SPC APIs need no sign-in, so the
    URL is the only setting and it has no default.
    """
    url = (env.get("QA_SPC_API_URL") or "").strip()
    if not url:
        raise ValueError("QA_SPC_API_URL must be set and non-blank")

    def build() -> Any:
        from src.integrations.spc.readonly import readonly_spc_client

        return readonly_spc_client(url)

    return _get_cached_client(("spc", "spc"), (url,), build)


SPC_SPEC = DomainToolkitSpec(
    key="spc",
    prefix="spc_",
    title="SPC · MKHC",
    scope_note="Dữ liệu toàn hệ thống từ SPC; không phân quyền theo người dùng Meibook.",
    tools_module="src.integrations.spc.tools",
    allow=tuple(_SPC_REGISTRY),
    env_required=("QA_SPC_API_URL",),
    client_factory=_spc_client_factory,
)


def configured(spec: DomainToolkitSpec, env: Mapping[str, str] | None = None) -> bool:
    """True when every required env var is present and non-blank."""
    source = os.environ if env is None else env
    return all((source.get(name) or "").strip() for name in spec.env_required)


# --- catalog ------------------------------------------------------------------

def tool_catalog(
    spec: DomainToolkitSpec,
    env: Mapping[str, str] | None = None,
) -> tuple[Tool, ...]:
    """Work schemas for the allow-listed vendored tools of ``spec``.

    Schemas are copied from the vendored registry and made strict
    (``additionalProperties=False``); the read-only snapshot is never mutated.
    Tools missing from the registry are skipped — the catalog test pins the
    expected count so vendored drift fails loudly in CI. A tool listed in
    ``spec.optional_tools`` is hidden while any of its env vars is blank
    (Review Focus #5: no always-failing tool reaches the catalog).
    """
    source = os.environ if env is None else env
    registry = _load_registry(spec)
    tools = []
    for name in spec.allow:
        optional_env = spec.optional_tools.get(name, ())
        if any(not (source.get(var) or "").strip() for var in optional_env):
            continue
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

# The MSM insight tools (``domain/msm/tools/insight_tools.py:15-64``) carry
# their report body in underscore keys — an ``_artifact``/``_view`` dict and
# an ``_llm`` digest string — while the only top-level list is
# ``_pill_targets``. A legitimately quiet factory (zero urgent rows) would
# then trip the empty-list heuristic below while real KPIs are present, so
# the NOT_FOUND return is gated on this payload check. The underscore legs
# exist because insight shapes carry the answer outside top-level lists;
# the check is deliberately scoped to them, so the flat Abnormal/5M1E
# contracts (``total`` + plain lists) keep their empty-result behaviour.
# The ``_view`` leg counts ONLY when the table actually carries rows or a
# positive total: the non-insight MSM read tools (``domain/msm/tools/
# read.py``) attach a ``table_view()`` dict even at zero results
# (``domain/msm/tools/views.py:89-98`` always returns 6 keys), and an empty
# table is the zero-result case itself — those shapes must stay NOT_FOUND
# just like every flat contract, for cross-domain consistency.
def _has_insight_payload(data: dict) -> bool:
    """True when ``data`` carries report payload in an underscore key.

    Legs: ``_llm`` as a non-blank (strip) digest string; ``_artifact`` as a
    non-empty dict; ``_view`` only when it actually carries rows or a
    positive total — an empty table at ``total: 0`` is not payload.
    """
    digest = data.get("_llm")
    if isinstance(digest, str) and digest.strip():
        return True
    artifact = data.get("_artifact")
    if isinstance(artifact, dict) and artifact:
        return True
    view = data.get("_view")
    if isinstance(view, dict):
        rows = view.get("rows")
        if isinstance(rows, list) and rows:
            return True
        total = view.get("total")
        if isinstance(total, int) and not isinstance(total, bool) and total > 0:
            return True
    return False


def map_result(spec: DomainToolkitSpec, data: Any) -> ToolResult:
    """Map one vendored tool result onto Work's ToolResult.

    Review Focus #4: no error branch may become VERIFIED, and no branch may
    leak upstream error content; texts are fixed per status. The empty-result
    NOT_FOUND heuristic is additionally gated on ``_has_insight_payload`` so
    insight payloads in underscore keys are never discarded.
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

    # SPC answers an unknown line with a blank record, and P charts are not
    # supported: the tool then returns fixed text and no data, never VERIFIED.
    if spec.key == "spc" and data.get("supported") is False:
        return ToolResult(
            f"Line {data.get('line')}: {data.get('message')}", status="NOT_FOUND"
        )

    total = data.get("total")
    lists = [value for value in data.values() if isinstance(value, list)]
    empty_total = (
        isinstance(total, int) and not isinstance(total, bool) and total == 0
    )
    if (
        empty_total or (lists and all(not value for value in lists))
    ) and not _has_insight_payload(data):
        message = f"Không tìm thấy dữ liệu trong {spec.title}."
        # Meibook's own SPC tools say what was searched, in fixed text; upstream
        # payloads of the other domains are never echoed.
        context = data.get("not_found") if spec.key == "spc" else None
        if context:
            message = f"{message} {context}"
        return ToolResult(message, status="NOT_FOUND")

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
    upstream, so every tool call is system-wide. The factory object is handed
    to the vendored fn by PARAMETER NAME (``client``/``tb``/``catalog``/``kb``,
    mirroring the vendored graph dispatcher) because some allow-listed fns
    take no client or a data param first. ``spec.extra_kwargs`` may add
    vendored hook kwargs per tool (e.g. the API-only ``_fetcher`` of the MSM
    insight tools); a raising hook (blank required env) fails closed like any
    other exception. When ``map_result`` VERIFIES a tool listed in
    ``spec.scope_note_overrides``, the generic scope note is replaced by the
    tool-specific one.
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
            extra_kwargs = (
                spec.extra_kwargs(os.environ, upstream_name)
                if spec.extra_kwargs
                else {}
            )
            client = spec.client_factory(os.environ, upstream_name)
            # Vendored graph convention (``domain/fivem1e/graph/nodes.py:131-141``):
            # inject the factory object by PARAMETER NAME, not positionally —
            # some allow-listed fns take no client at all (static-dict lookups
            # like ``lookup_department``) or a data param first
            # (``get_step_info(step_id, catalog=None)``). Args are copied first
            # so the factory object always wins a same-named collision
            # (schemas are additionalProperties=False; belt-and-braces).
            kwargs = dict(args)
            sig = inspect.signature(entry["fn"])
            for param in ("client", "tb", "catalog", "kb"):
                if param in sig.parameters:
                    kwargs[param] = client
            kwargs.update(extra_kwargs)
            data = await asyncio.wait_for(
                asyncio.to_thread(entry["fn"], **kwargs),
                QA_TOOL_TIMEOUT,
            )
        except Exception:  # never leak upstream failure details (Review Focus #4)
            return ToolResult(
                f"Không truy vấn được {spec.title}; không suy đoán dữ liệu.",
                status="UNAVAILABLE",
            )
        result = map_result(spec, data)
        if (
            result.status == "VERIFIED"
            and upstream_name in spec.scope_note_overrides
        ):
            result.details["scope_note"] = spec.scope_note_overrides[upstream_name]
        return result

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

FIVEM1E_TOOLS: tuple[Tool, ...] = tool_catalog(FIVEM1E_SPEC)
MSM_TOOLS: tuple[Tool, ...] = tool_catalog(MSM_SPEC)
SPC_TOOLS: tuple[Tool, ...] = tool_catalog(SPC_SPEC)

QA_SPECS = (ABNORMAL_SPEC, FIVEM1E_SPEC, MSM_SPEC, SPC_SPEC)


# --- Work wiring ------------------------------------------------------------------

def _spec_tools(
    spec: DomainToolkitSpec,
    env: Mapping[str, str] | None,
) -> tuple[Tool, ...]:
    """Work schemas for ``spec``: catalog tools plus Meibook-side extras.

    Mirrors ``build_backends``' domain split: ``open_in_source`` is
    Abnormal-only by design — 5M1E/MSM deflect per-user questions through
    the SYSTEM rules alone, so they register the plain catalog (wave-2
    scope decision).
    """
    catalog = tool_catalog(spec, env)
    if spec.key == "abnormal":
        return (*catalog, _open_in_source_tool(spec))
    return catalog


def register_qa_tools(
    work: Any,
    *,
    enabled: bool,
    env: Mapping[str, str] | None = None,
    specs: tuple[DomainToolkitSpec, ...] = QA_SPECS,
) -> dict[str, Backend]:
    """Wire every configured QA domain in ``specs`` into a Work-like ``work``.

    ``work`` is injected (production passes ``src.api.work_agent``; tests pass
    a duck-typed fake) so the wiring is exercisable without importing the
    app. Each spec is skipped when ``enabled`` is False or its required env
    is incomplete (fail-closed per domain); a registered domain contributes
    ``_spec_tools(spec, env)`` to ``work.register_tools`` and its
    ``build_backends(spec)`` to the returned map. Returns ``{}`` when no spec
    registers — the caller merges the result into ``work.configure(backends=...)``
    unconditionally.

    The caller must invoke this BEFORE ``work.configure``: configure replaces
    the whole backend map, so the QA backends have to be part of that same
    merge. (The tool registration itself is independent of configure, which
    only touches ``_backends``.)
    """
    if not enabled:
        return {}
    backends: dict[str, Backend] = {}
    for spec in specs:
        if not configured(spec, env):
            continue
        work.register_tools(_spec_tools(spec, env))
        backends.update(build_backends(spec))
    return backends


def register_abnormal_tools(
    work: Any,
    *,
    enabled: bool,
    env: Mapping[str, str] | None = None,
) -> dict[str, Backend]:
    """Phase-1 entry point: wire only the Abnormal QA tools.

    Thin wrapper over ``register_qa_tools`` with ``specs=(ABNORMAL_SPEC,)``,
    keeping the exact phase-1 signature and behavior: Abnormal tools plus
    ``abn_open_in_source``; ``{}`` unless enabled and the required env is
    complete.
    """
    return register_qa_tools(
        work, enabled=enabled, env=env, specs=(ABNORMAL_SPEC,)
    )
