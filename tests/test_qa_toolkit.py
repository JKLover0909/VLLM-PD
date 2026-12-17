"""Tests for the shared QA toolkit adapter (src/api/qa_toolkit.py).

Pins the plan's Review Focus #3 (module import survives without
configuration; ``configured()`` is False) and #4 (no upstream error branch
may become VERIFIED or leak internal details), plus the read-only
guarantees: allow-listed, prefixed, strict, guest-denied tool schemas;
system-wide scope labels; a hard timeout; and the deep-link escape hatch for
per-user questions.
"""

import dataclasses
import importlib
import sys
import time
from types import SimpleNamespace as NS

import pytest

from src.api import qa_toolkit
from src.api.work_agent import Context

ENV_KEYS = ("QA_ABNORMAL_API_URL", "QA_ABNORMAL_USER", "QA_ABNORMAL_PASS")
FAKE_ENV = {
    "QA_ABNORMAL_API_URL": "http://mes-api.invalid",
    "QA_ABNORMAL_USER": "svc-reader",
    "QA_ABNORMAL_PASS": "synthetic-pass",
}
FAKE_F5_ENV = {"QA_FIVEM1E_API_URL": "http://5m1e.invalid", "QA_FIVEM1E_USER": "svc", "QA_FIVEM1E_PASS": "x"}
FAKE_MSM_ENV = {"MSM_USER": "svc", "MSM_PASSWORD": "x"}


def _ctx():
    return Context(NS(id="000000"), "vi")


def _set_env(monkeypatch):
    for name, value in FAKE_ENV.items():
        monkeypatch.setenv(name, value)


def _del_env(monkeypatch):
    for name in ENV_KEYS:
        monkeypatch.delenv(name, raising=False)


# --- Review Focus #3: safe import without configuration --------------------


def test_import_without_config_is_safe(monkeypatch):
    _del_env(monkeypatch)
    importlib.reload(qa_toolkit)
    assert qa_toolkit.configured(qa_toolkit.ABNORMAL_SPEC) is False
    # the module still builds its catalog after a config-free (re)import
    assert len(qa_toolkit.ABNORMAL_TOOLS) == 6


# --- client factory: fail closed on blank env (final review Minor #1) --------


@pytest.mark.parametrize("name", ENV_KEYS)
@pytest.mark.parametrize("blank", ["", "   "])
def test_factory_rejects_blank_env(name, blank):
    """A blank/whitespace-only env must raise before the vendored
    AbnormalClient can silently fall back to its hard-coded host
    (``domain/abnormal/client.py:37``); the message is fixed and never
    contains the env value."""
    env = dict(FAKE_ENV)
    env[name] = blank
    with pytest.raises(ValueError) as excinfo:
        qa_toolkit._abnormal_client_factory(env, "search_reports")
    assert str(excinfo.value) == "QA_ABNORMAL_* must be set and non-blank"


def test_factory_accepts_valid_env_and_passes_stripped_values(monkeypatch):
    import domain.abnormal.readonly as readonly_mod

    seen = {}

    def fake_client(username, password, api_url):
        seen.update(username=username, password=password, api_url=api_url)
        return "client"

    monkeypatch.setattr(readonly_mod, "readonly_abnormal_client", fake_client)
    env = {
        "QA_ABNORMAL_API_URL": "  http://mes-api.invalid/  ",
        "QA_ABNORMAL_USER": "  svc-reader ",
        "QA_ABNORMAL_PASS": "  synthetic-pass ",
    }
    assert qa_toolkit._abnormal_client_factory(env, "search_reports") == "client"
    assert seen == {
        "username": "svc-reader",
        "password": "synthetic-pass",
        "api_url": "http://mes-api.invalid",
    }


# --- stub mechanism: exact names only, never shadowing real modules ---------


def test_stub_never_shadows_real_submodules(tmp_path, monkeypatch):
    """Container regression: the heavy package exists for real but one leaf
    submodule is missing (langgraph installed, langgraph-checkpoint-sqlite
    absent). Only the exact missing name may be stubbed; real sibling
    submodules must stay real, because later importers (src/agent/graph.py
    imports langgraph.graph after qa_toolkit) must get real code."""
    root = tmp_path / "heavy_root"
    pkg = root / "heavytest"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("")
    (pkg / "realmod.py").write_text('SENTINEL = "real-submodule"\n')
    (pkg / "consumer.py").write_text(
        "from heavytest.missingleaf import THING\n"
        "from heavytest import realmod\n"
    )
    monkeypatch.syspath_prepend(str(root))
    monkeypatch.setattr(
        qa_toolkit, "_HEAVY_STUB_TOPS", frozenset({"heavytest"})
    )
    try:
        # (a) the vendored import survives the missing leaf
        module = qa_toolkit._import_vendored("heavytest.consumer")
        assert module is sys.modules["heavytest.consumer"]
        # (b) the real sibling submodule was not shadowed by the stub
        realmod = sys.modules["heavytest.realmod"]
        assert realmod.SENTINEL == "real-submodule"
        assert not isinstance(realmod, qa_toolkit._StubModule)
        assert getattr(realmod, "__file__", None)
        # (c) only the missing name got stubbed — nothing else in the chain
        stubbed = sorted(
            name for name in sys.modules
            if name.startswith("heavytest")
            and isinstance(sys.modules[name], qa_toolkit._StubModule)
        )
        assert stubbed == ["heavytest.missingleaf"]
    finally:
        for name in [k for k in sys.modules if k.startswith("heavytest")]:
            del sys.modules[name]


def test_stub_chain_advances_one_missing_name_per_round(tmp_path, monkeypatch):
    """Minimal-env scenario: the whole heavy package is absent. Stubs are
    empty packages (``__path__ == []``), so each missing level is discovered
    by the retry loop instead of being pre-stubbed as a bundle."""
    root = tmp_path / "absent_root"
    root.mkdir()
    (root / "chain_consumer.py").write_text(
        "from absentpkg.deep.leaf import X\n"
    )
    monkeypatch.syspath_prepend(str(root))
    monkeypatch.setattr(
        qa_toolkit, "_HEAVY_STUB_TOPS", frozenset({"absentpkg"})
    )
    try:
        module = qa_toolkit._import_vendored("chain_consumer")
        assert module is sys.modules["chain_consumer"]
        assert sys.modules["absentpkg"].__path__ == []
        assert isinstance(sys.modules["absentpkg.deep"], qa_toolkit._StubModule)
        assert isinstance(sys.modules["absentpkg.deep.leaf"], qa_toolkit._StubModule)
    finally:
        for name in [k for k in sys.modules if k.startswith(("absentpkg", "chain_consumer"))]:
            del sys.modules[name]


# --- catalog: allowlist, prefix, strictness, guest denial --------------------


def test_catalog_is_allowlisted_and_strict():
    spec = qa_toolkit.ABNORMAL_SPEC
    tools = qa_toolkit.tool_catalog(spec)
    assert [tool.name for tool in tools] == [f"abn_{name}" for name in spec.allow]
    assert len(tools) == 5
    assert all(tool.guest_allowed is False for tool in tools)
    banned = ("navigate", "confirm", "delete", "write")
    for tool in tools:
        params = tool.schema()["function"]["parameters"]
        assert params["additionalProperties"] is False
        assert not any(word in tool.name for word in banned)
    # the vendored snapshot must not be mutated by the schema copy
    from domain.abnormal.tools.registry import TOOLS as vendored

    for tool in tools:
        upstream = vendored[tool.name.removeprefix("abn_")]
        assert tool.argument_schema is not upstream["parameters"]


# --- Review Focus #4: map_result branches ------------------------------------


def test_map_result_error_branches():
    spec = qa_toolkit.ABNORMAL_SPEC

    result = qa_toolkit.map_result(spec, "not-a-dict")
    assert result.status == "ERROR"
    assert result.text == "Kết quả không hợp lệ."

    for code in ("UNAVAILABLE", "TIMEOUT", "AUTH", "UPSTREAM"):
        result = qa_toolkit.map_result(
            spec, {"error": code, "detail": "noi-bo-can-an"}
        )
        assert result.status == "UNAVAILABLE"
        assert "noi-bo-can-an" not in result.text

    result = qa_toolkit.map_result(
        spec, {"error": "BAD_ARGS", "message": "gia-tri-can-an"}
    )
    assert result.status == "ERROR"
    assert "gia-tri-can-an" not in result.text

    result = qa_toolkit.map_result(spec, {"total": 0, "rows": []})
    assert result.status == "NOT_FOUND"
    assert result.text.startswith("Không tìm thấy")

    result = qa_toolkit.map_result(spec, {"processes": []})
    assert result.status == "NOT_FOUND"

    result = qa_toolkit.map_result(spec, {"total": 1, "rows": [{"x": 1}]})
    assert result.status == "VERIFIED"
    assert not result.unverified
    assert result.details == {"scope": "system", "scope_note": spec.scope_note}
    assert result.sources[0]["source_scope"] == "abnormal"
    assert result.sources[0]["title"] == spec.title
    assert result.sources[0]["type"] == "database"
    assert result.sources[0]["preview"] == result.text[:200]


def test_map_result_truncates_long_payload():
    spec = qa_toolkit.ABNORMAL_SPEC
    data = {
        "total": 1,
        "rows": [{"payload": "d" * (qa_toolkit.MAX_RESULT_CHARS + 100)}],
    }
    result = qa_toolkit.map_result(spec, data)
    assert result.status == "VERIFIED"
    assert result.text.endswith("… (đã rút gọn)")
    assert len(result.text) <= qa_toolkit.MAX_RESULT_CHARS + len("… (đã rút gọn)")


# --- insight payload keys: a quiet factory must not read as NOT_FOUND ---------


def test_map_result_flat_shapes_keep_not_found():
    """Flat Abnormal/5M1E contracts (``total`` + plain lists, no underscore
    payload keys) keep the empty-result behaviour unchanged."""
    for spec in (qa_toolkit.ABNORMAL_SPEC, qa_toolkit.FIVEM1E_SPEC):
        result = qa_toolkit.map_result(spec, {"total": 0, "reports": []})
        assert result.status == "NOT_FOUND"
        assert result.text.startswith("Không tìm thấy")
        result = qa_toolkit.map_result(spec, {"rows": []})
        assert result.status == "NOT_FOUND"


def test_map_result_insight_shapes_with_payload_are_verified():
    """The MSM insight tools carry the report body in underscore keys
    (``_artifact``/``_view`` dicts, ``_llm`` digest str) while the only
    top-level list is ``_pill_targets``; an empty pill list (quiet factory)
    must not mask that payload as NOT_FOUND."""
    # executive-report shape: real artifact + digest, zero pill targets
    result = qa_toolkit.map_result(
        qa_toolkit.MSM_SPEC,
        {
            "_artifact": {
                "report_type": "msm_executive_report",
                "kpis": [{"key": "compliance", "label": "Tỷ lệ tuân thủ",
                          "value": "98,5%"}],
            },
            "_pill_targets": [],
            "_llm": "Báo cáo điều hành Hiệu chuẩn MSM: tỷ lệ tuân thủ 98,5%.",
        },
    )
    assert result.status == "VERIFIED"
    assert "msm_executive_report" in result.text
    assert "Tỷ lệ tuân thủ" in result.text
    assert result.details["scope"] == "system"

    # urgent shape: real ``_view`` rows (total > 0), empty pills, digest
    result = qa_toolkit.map_result(
        qa_toolkit.MSM_SPEC,
        {
            "_view": {
                "kind": "table",
                "title": "Danh mục hành động khẩn cấp (Cần xử lý)",
                "rows": [["M-0001", "Máy A", "PD", "HIGH", "quá hạn 3 ngày", "x"]],
                "total": 1,
            },
            "_pill_targets": [],
            "_llm": "Phân tích chuyên sâu danh mục việc khẩn cấp (1 việc).",
        },
    )
    assert result.status == "VERIFIED"
    assert "M-0001" in result.text

    # payload in any single underscore key is enough
    result = qa_toolkit.map_result(
        qa_toolkit.MSM_SPEC,
        {"_view": {"rows": [["M-0002"]], "total": 1}, "_pill_targets": [],
         "_llm": ""},
    )
    assert result.status == "VERIFIED"
    result = qa_toolkit.map_result(
        qa_toolkit.MSM_SPEC,
        {"_artifact": {"kpis": [{"key": "overdue"}]}, "_pill_targets": []},
    )
    assert result.status == "VERIFIED"


def test_map_result_zero_result_table_shape_stays_not_found():
    """Non-insight MSM read tools attach ``_view``/``_llm`` even at zero
    results: ``table_view()`` always returns a 6-key dict
    (``domain/msm/tools/views.py:89-98``) and their ``_llm`` is a dict
    (``llm_digest``). An empty table at ``total: 0`` is the zero-result
    case itself, not payload — NOT_FOUND, consistent with the flat
    Abnormal/5M1E contracts."""
    result = qa_toolkit.map_result(
        qa_toolkit.MSM_SPEC,
        {
            "count": 0,
            "items": [],
            "truncated": False,
            "source": "MSM_MACHINE_GET_001",
            "_view": {
                "kind": "table", "title": "T", "columns": [],
                "rows": [], "total": 0, "export_id": None,
            },
            "_llm": {"total": 0},
        },
    )
    assert result.status == "NOT_FOUND"
    assert result.text.startswith("Không tìm thấy")


def test_map_result_view_with_real_rows_is_verified():
    """A ``_view`` carrying actual rows is payload: VERIFIED."""
    result = qa_toolkit.map_result(
        qa_toolkit.MSM_SPEC,
        {
            "count": 1,
            "items": [{"machineId": "M-0001"}],
            "_view": {
                "kind": "table", "title": "T", "columns": ["Mã máy"],
                "rows": [["M-0001"]], "total": 1, "export_id": None,
            },
            "_llm": {"total": 1},
        },
    )
    assert result.status == "VERIFIED"
    assert "M-0001" in result.text


def test_map_result_view_positive_total_without_rows_is_verified():
    """``total`` > 0 counts as payload even when ``rows`` is empty (display
    rows capped away): the table reports real data, not the zero-result
    case."""
    result = qa_toolkit.map_result(
        qa_toolkit.MSM_SPEC,
        {
            "count": 5,
            "items": [],
            "_view": {
                "kind": "table", "title": "T", "columns": [],
                "rows": [], "total": 5, "export_id": None,
            },
            "_llm": {"total": 5},
        },
    )
    assert result.status == "VERIFIED"


@pytest.mark.parametrize("data", [
    {"_artifact": {}, "_pill_targets": [], "_llm": ""},
    {"_artifact": {}, "_pill_targets": [], "_llm": "   "},
    {"_view": {}, "_pill_targets": [], "_llm": ""},
    {"_pill_targets": [], "_llm": ""},
    {"total": 0, "_pill_targets": [], "_llm": ""},
    {"total": 0, "reports": [], "_llm": "  "},
])
def test_map_result_genuinely_empty_insight_stays_not_found(data):
    """Anti-overcorrection pin: blank/whitespace ``_llm`` and empty or absent
    ``_artifact``/``_view`` carry no payload — NOT_FOUND stays."""
    result = qa_toolkit.map_result(qa_toolkit.MSM_SPEC, data)
    assert result.status == "NOT_FOUND"
    assert result.text.startswith("Không tìm thấy")


def test_map_result_error_branch_wins_over_insight_payload():
    """Review Focus #4 discipline: the error branch stays first. The vendored
    ORACLE_UNAVAILABLE dicts also carry ``_llm``, but they must map to the
    fixed UNAVAILABLE text, never to VERIFIED."""
    result = qa_toolkit.map_result(
        qa_toolkit.MSM_SPEC,
        {"error": "ORACLE_UNAVAILABLE", "message": "noi-bo-can-an",
         "_llm": "Không thể kết nối cơ sở dữ liệu."},
    )
    assert result.status == "UNAVAILABLE"
    assert "noi-bo-can-an" not in result.text


@pytest.mark.asyncio
async def test_executive_report_backend_quiet_factory_is_verified(monkeypatch):
    """Real vendored ``get_executive_report`` through the backend: a quiet
    factory (zero urgent rows -> ``_pill_targets == []``) still yields the
    artifact KPIs and the digest — a routine "báo cáo điều hành MSM" query
    must not answer "không tìm thấy dữ liệu". Hermetic: the QA-ETL
    ViewApiClient is replaced (same pattern as the fetcher tests)."""
    for name, value in {**FAKE_MSM_ENV, "MSM_VIEW_API_KEY": "k"}.items():
        monkeypatch.setenv(name, value)

    views = {
        "data_as_of": [{"AS_OF_DATE": "2026-12-15"}],
        "equipment_status": [
            {
                "IS_ACTIVE": "Y", "IS_ARCHIVE": "N", "IS_OVERDUE": "N",
                "CALIBRATION_STATUS_CALC": "OK", "DEPARTMENT_NAME": "PD",
            },
        ],
        "calibration_action": [],
        "calibration_forecast": [],
    }

    class FakeViewApiClient:
        def __init__(self, base_url=None, api_key=None, **kwargs):
            pass

        def fetch_all_views(self):
            return dict(views)

    view_api = qa_toolkit._import_vendored("domain.msm.insight.view_api")
    monkeypatch.setattr(view_api, "ViewApiClient", FakeViewApiClient)

    backends = qa_toolkit.build_backends(qa_toolkit.MSM_SPEC)
    result = await backends["msm_get_executive_report"]({}, _ctx())
    assert result.status == "VERIFIED"
    assert "Không tìm thấy" not in result.text
    assert "Báo cáo điều hành" in result.text  # digest + artifact title
    assert "Tỷ lệ tuân thủ" in result.text  # artifact KPI label


# --- backends ----------------------------------------------------------------


@pytest.mark.asyncio
async def test_backend_denies_when_unconfigured(monkeypatch):
    _del_env(monkeypatch)

    def boom(env, tool_name):
        raise AssertionError("client factory must not run while unconfigured")

    spec = dataclasses.replace(qa_toolkit.ABNORMAL_SPEC, client_factory=boom)
    backends = qa_toolkit.build_backends(spec)
    assert set(backends) == {f"abn_{name}" for name in spec.allow} | {
        "abn_open_in_source"
    }
    result = await backends["abn_search_reports"](
        {"form_id": "Q0202-06-20261027-0007"}, _ctx()
    )
    assert result.status == "UNAVAILABLE"
    assert "chưa được cấu hình" in result.text


@pytest.mark.asyncio
async def test_backend_calls_client_with_args(monkeypatch):
    _set_env(monkeypatch)
    seen = []

    class FakeClient:
        def list_reports(self, abnormal="AB_PRODUCT_MKHC", condition=None, limit=16, offset=0):
            seen.append(("list_reports", abnormal, condition, limit))
            return [{
                "Form_Id": "Q0202-07-20261201-0001",
                "Lot_Id": "LOT-1",
                "Product_Id": "P-1",
                "Abnormal_Level": "A",
                "Occur_Department": "AOI",
                "Abnormal_Finder": "Nguyen Van A",
                "Progress": "50%",
                "Status": "1",
                "Step_Name": "containment",
                "Current_Step": "P3",
                "Full_Name": "Nguyen Van B",
            }]

        def count_reports(self, abnormal="AB_PRODUCT_MKHC", condition=None):
            seen.append(("count_reports", abnormal, condition))
            return 1

    spec = dataclasses.replace(
        qa_toolkit.ABNORMAL_SPEC, client_factory=lambda _env, _name: FakeClient()
    )
    backends = qa_toolkit.build_backends(spec)

    result = await backends["abn_search_reports"](
        {"form_id": "Q0202-07-20261201-0001"}, _ctx()
    )
    assert result.status == "VERIFIED"
    assert "Q0202-07-20261201-0001" in result.text
    assert [call[0] for call in seen] == ["list_reports", "count_reports"]
    assert seen[0][1] == "AB_MACHINE_MKHC"  # Q0202-07 form -> machine partition
    assert seen[0][2]["Form_Id"] == "Q0202-07-20261201-0001"
    assert seen[0][3] == 5  # search_reports default limit


@pytest.mark.asyncio
async def test_backend_timeout_is_unavailable(monkeypatch):
    _set_env(monkeypatch)
    monkeypatch.setattr(qa_toolkit, "QA_TOOL_TIMEOUT", 0.05)

    class SlowClient:
        def list_reports(self, **kwargs):
            time.sleep(0.3)
            return []

    spec = dataclasses.replace(
        qa_toolkit.ABNORMAL_SPEC, client_factory=lambda _env, _name: SlowClient()
    )
    backends = qa_toolkit.build_backends(spec)
    result = await backends["abn_get_stuck_reports"]({}, _ctx())
    assert result.status == "UNAVAILABLE"
    assert "Không truy vấn được" in result.text


# --- deep link for per-user questions ----------------------------------------


def test_open_in_source_tool_is_strict_and_guest_denied(monkeypatch):
    import domain.abnormal.config as abnormal_config

    monkeypatch.setattr(
        abnormal_config, "MES_WEB_URL", "http://mes-web.invalid"
    )
    names = [tool.name for tool in qa_toolkit.ABNORMAL_TOOLS]
    assert len(names) == 6
    tool = next(t for t in qa_toolkit.ABNORMAL_TOOLS if t.name == "abn_open_in_source")
    assert tool.guest_allowed is False
    params = tool.schema()["function"]["parameters"]
    assert params["additionalProperties"] is False
    assert params["required"] == ["form_id"]
    assert "form_id" in params["properties"]


@pytest.mark.asyncio
async def test_open_in_source_backend_builds_url(monkeypatch):
    import domain.abnormal.config as abnormal_config

    monkeypatch.setattr(
        abnormal_config, "MES_WEB_URL", "http://mes-web.invalid"
    )
    backends = qa_toolkit.build_backends(qa_toolkit.ABNORMAL_SPEC)
    result = await backends["abn_open_in_source"](
        {"form_id": "Q0202-07-20261201-0001"}, _ctx()
    )
    assert result.status == "VERIFIED"
    assert result.text.startswith("http://mes-web.invalid")
    assert "formid=" in result.text
    assert "Q0202-07-20261201-0001" in result.text
    assert result.details.get("scope") == "system"


# --- wave 2: 5M1E + MSM — stub, registry normalizer, catalog, factories ------


def test_oracledb_in_stub_tops():
    assert "oracledb" in qa_toolkit._HEAVY_STUB_TOPS


def test_msm_registry_imports_with_oracledb_stub():
    mod = qa_toolkit._import_vendored("domain.msm.tools")
    assert "get_overview" in mod.REGISTRY


def test_msm_normalize_entry_shape_and_kind_filter():
    """A read ``ToolSpec`` normalizes to the adapter entry shape; write specs
    are dropped (``None``) so the Work surface stays read-only."""
    import domain.msm.tools as msm_tools

    read_spec = msm_tools.REGISTRY["get_overview"]
    normalized = qa_toolkit._msm_normalize_entry(read_spec)
    assert set(normalized) == {"description", "parameters", "fn"}
    assert normalized["description"] == read_spec.description
    assert normalized["fn"] is read_spec.fn
    assert normalized["parameters"] == {
        "type": "object",
        "properties": read_spec.params or {},
        "required": read_spec.required or [],
    }

    write_specs = [s for s in msm_tools.REGISTRY.values() if s.kind == "write"]
    assert write_specs, "vendored registry must contain write tools to pin the filter"
    assert all(qa_toolkit._msm_normalize_entry(s) is None for s in write_specs)


def test_fivem1e_catalog_counts_and_prefix():
    # đủ key catalog → 21 tool (FAKE_F5_ENV không có key sẽ chỉ ra 16 — xem test_optional_tools)
    tools = qa_toolkit.tool_catalog(
        qa_toolkit.FIVEM1E_SPEC,
        env={**FAKE_F5_ENV, "FIVEM1E_CATALOG_API_KEY": "k"},
    )
    assert len(tools) == 21
    assert all(t.name.startswith("f5_") for t in tools)
    assert all(t.argument_schema.get("additionalProperties") is False for t in tools)


def test_fivem1e_catalog_includes_hidden_tools():
    names = {t.name for t in qa_toolkit.tool_catalog(
        qa_toolkit.FIVEM1E_SPEC, env={**FAKE_F5_ENV, "FIVEM1E_CATALOG_API_KEY": "k"})}
    assert {"f5_get_volume_trend", "f5_get_division_workload", "f5_explain_field",
            "f5_search_by_field"} <= names


def test_optional_tools_hidden_when_env_blank():
    without = qa_toolkit.tool_catalog(qa_toolkit.FIVEM1E_SPEC, env=FAKE_F5_ENV)
    assert len(without) == 16          # 21 - 5 catalog
    with_key = qa_toolkit.tool_catalog(
        qa_toolkit.FIVEM1E_SPEC,
        env={**FAKE_F5_ENV, "FIVEM1E_CATALOG_API_KEY": "k"},
    )
    assert len(with_key) == 21


def test_msm_catalog_counts_and_insight_gating():
    env = FAKE_MSM_ENV
    assert len(qa_toolkit.tool_catalog(qa_toolkit.MSM_SPEC, env=env)) == 7
    assert len(qa_toolkit.tool_catalog(qa_toolkit.MSM_SPEC, env={**env, "MSM_VIEW_API_KEY": "k"})) == 10


@pytest.mark.parametrize("name", ["QA_FIVEM1E_API_URL", "QA_FIVEM1E_USER", "QA_FIVEM1E_PASS"])
def test_fivem1e_factory_rejects_blank_env(name):
    env = dict(FAKE_F5_ENV)
    env[name] = "  "
    with pytest.raises(ValueError) as ei:
        qa_toolkit._fivem1e_client_factory(env, "search_reports")
    assert "QA_FIVEM1E_*" in str(ei.value)


def test_msm_factory_rejects_blank_env():
    with pytest.raises(ValueError):
        qa_toolkit._msm_client_factory({"MSM_USER": "", "MSM_PASSWORD": "x"}, "get_overview")


# --- wave 2 task 2: client cache, insight fetcher, scope notes ----------------


def test_client_cache_reuses_client_for_same_env(monkeypatch):
    """Review Focus #4: rebuilding the client on every tool call would storm
    the upstream sign-in; the same env fingerprint must reuse the instance."""
    monkeypatch.setattr(qa_toolkit, "_CLIENT_CACHE", {})
    calls = {"n": 0}

    def build():
        calls["n"] += 1
        return object()

    a = qa_toolkit._get_cached_client(("k", "web"), ("v1",), build)
    b = qa_toolkit._get_cached_client(("k", "web"), ("v1",), build)
    assert a is b and calls["n"] == 1


def test_client_cache_rebuilds_on_env_change(monkeypatch):
    """A changed env fingerprint invalidates the cache entry: build runs
    again and a new instance is returned."""
    monkeypatch.setattr(qa_toolkit, "_CLIENT_CACHE", {})
    calls = {"n": 0}

    def build():
        calls["n"] += 1
        return object()

    a = qa_toolkit._get_cached_client(("k", "web"), ("v1",), build)
    b = qa_toolkit._get_cached_client(("k", "web"), ("v2",), build)
    assert a is not b and calls["n"] == 2


@pytest.mark.parametrize("code", ["ORACLE_UNAVAILABLE", "catalog_unavailable"])
def test_new_unavailable_codes_map_to_unavailable(code):
    """The two vendored wave-2 upstream codes mean "source not reachable
    right now": they map to UNAVAILABLE, never to ERROR or VERIFIED."""
    r = qa_toolkit.map_result(qa_toolkit.MSM_SPEC, {"error": code})
    assert r.status == "UNAVAILABLE"


@pytest.mark.asyncio
async def test_insight_uses_injected_fetcher_never_oracle(monkeypatch):
    """Review Focus #3: the insight tools must run through the injected
    API-only fetcher. The vendored Oracle fallback is booby-trapped, so
    reaching it would surface as UNAVAILABLE (AssertionError) instead of a
    data result."""
    for name, value in {**FAKE_MSM_ENV, "MSM_VIEW_API_KEY": "k"}.items():
        monkeypatch.setenv(name, value)

    oracle_views = qa_toolkit._import_vendored("domain.msm.insight.oracle_views")

    def boom():
        raise AssertionError("Oracle path must never run in Meibook")

    monkeypatch.setattr(oracle_views, "fetch_all_views", boom)

    view_api = qa_toolkit._import_vendored("domain.msm.insight.view_api")
    empty_views = {
        "data_as_of": [],
        "equipment_status": [],
        "calibration_action": [],
        "calibration_forecast": [],
    }
    seen = {}

    class FakeViewApiClient:
        def __init__(self, base_url=None, api_key=None, **kwargs):
            seen["base_url"] = base_url
            seen["api_key"] = api_key

        def fetch_all_views(self):
            return dict(empty_views)

    monkeypatch.setattr(view_api, "ViewApiClient", FakeViewApiClient)

    backends = qa_toolkit.build_backends(qa_toolkit.MSM_SPEC)
    result = await backends["msm_get_urgent_actions"]({}, _ctx())
    assert result.status in ("VERIFIED", "NOT_FOUND")
    assert seen["api_key"] == "k"


@pytest.mark.asyncio
async def test_insight_fetcher_failure_maps_unavailable(monkeypatch):
    """A dead QA-ETL API surfaces as the vendored ORACLE_UNAVAILABLE dict;
    the backend must map it to the fixed UNAVAILABLE text with no detail."""
    for name, value in {**FAKE_MSM_ENV, "MSM_VIEW_API_KEY": "k"}.items():
        monkeypatch.setenv(name, value)

    view_api = qa_toolkit._import_vendored("domain.msm.insight.view_api")
    unavailable = view_api.ViewApiUnavailable

    class DownViewApiClient:
        def __init__(self, base_url=None, api_key=None, **kwargs):
            pass

        def fetch_all_views(self):
            raise unavailable("down")

    monkeypatch.setattr(view_api, "ViewApiClient", DownViewApiClient)

    backends = qa_toolkit.build_backends(qa_toolkit.MSM_SPEC)
    result = await backends["msm_get_urgent_actions"]({}, _ctx())
    assert result.status == "UNAVAILABLE"
    assert result.text == (
        f"Không truy vấn được {qa_toolkit.MSM_SPEC.title}; không suy đoán dữ liệu."
    )
    assert "down" not in result.text


@pytest.mark.asyncio
async def test_insight_backend_without_view_key_is_unavailable(monkeypatch):
    """The optional-tools gate hides the insight tools while
    MSM_VIEW_API_KEY is blank, but a direct backend call must still fail
    closed (fetcher guard ValueError -> UNAVAILABLE), never reach Oracle.
    The vendored ``agent/.env`` may pollute os.environ at import, so the
    key is deleted explicitly instead of assumed absent."""
    for name, value in FAKE_MSM_ENV.items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv("MSM_VIEW_API_KEY", raising=False)

    backends = qa_toolkit.build_backends(qa_toolkit.MSM_SPEC)
    result = await backends["msm_get_urgent_actions"]({}, _ctx())
    assert result.status == "UNAVAILABLE"
    assert "Không truy vấn được" in result.text


@pytest.mark.parametrize("env", [
    {},
    {"MSM_VIEW_API_KEY": ""},
    {"MSM_VIEW_API_KEY": "   "},
])
def test_msm_api_fetcher_blank_key_raises(env):
    """Direct pin for the fetcher's fail-closed guard. The integration test
    above cannot pin it uniquely: the vendored ``ViewApiClient.get()`` raises
    ``ViewApiUnavailable`` for a missing key anyway, so the backend outcome
    (UNAVAILABLE) is identical with or without the guard. Whitespace-only
    counts as blank (strip discipline); the message is fixed and never
    contains the env value."""
    with pytest.raises(ValueError) as ei:
        qa_toolkit._msm_api_fetcher(env)
    assert str(ei.value) == "MSM_VIEW_API_KEY must be set and non-blank"


@pytest.mark.asyncio
async def test_scope_note_override_applied(monkeypatch):
    """The five catalog tools carry the Tier B scope note instead of the
    default 5M1E note (``spec.scope_note_overrides``)."""
    for name, value in {**FAKE_F5_ENV, "FIVEM1E_CATALOG_API_KEY": "k"}.items():
        monkeypatch.setenv(name, value)

    class FakeCatalogClient:
        def get(self, view, **params):
            assert view == "volume-monthly"
            return {
                "rows": [{
                    "YEAR_NUM": 2026, "MONTH_NUM": 12, "PERIOD": "2026-12",
                    "REPORT_COUNT": 3, "MOM_CHANGE": 1, "ROLLING_3M_COUNT": 5,
                }],
                "as_of_date": "2026-12-16",
                "data_status": "OK",
            }

    spec = dataclasses.replace(
        qa_toolkit.FIVEM1E_SPEC,
        client_factory=lambda env, tool_name: FakeCatalogClient(),
    )
    backends = qa_toolkit.build_backends(spec)
    result = await backends["f5_get_volume_trend"]({}, _ctx())
    assert result.status == "VERIFIED"
    assert result.details["scope_note"] == qa_toolkit._FIVEM1E_CATALOG_SCOPE_NOTE


@pytest.mark.asyncio
async def test_mixed_tool_archive_branch_fails_clean(monkeypatch):
    """Step 5 pin: MSM_MACHINE_ARCHIVE_GET_001 sits outside the read-only
    allowlist (``domain/msm/readonly.py:15-21``), so the archive branch of
    search_machines/get_machine_detail raises and the backend maps it to
    UNAVAILABLE — never a misleading empty result, never a crash."""
    for name, value in FAKE_MSM_ENV.items():
        monkeypatch.setenv(name, value)

    class FakeToolbox:
        """Stands in for the readonly Toolbox: ``tb.c.rows(...)`` is the
        single hop; the gate refuses the archive API id."""

        def __init__(self):
            self.c = self

        def rows(self, api_id, params=None):
            if api_id == "MSM_MACHINE_ARCHIVE_GET_001":
                raise RuntimeError(
                    "read-only session refused GET MSM_MACHINE_ARCHIVE_GET_001"
                )
            return []

    spec = dataclasses.replace(
        qa_toolkit.MSM_SPEC,
        client_factory=lambda env, tool_name: FakeToolbox(),
    )
    backends = qa_toolkit.build_backends(spec)

    detail = await backends["msm_get_machine_detail"]({"machine_id": "M-0001"}, _ctx())
    assert detail.status == "UNAVAILABLE"
    assert "Không truy vấn được" in detail.text

    search = await backends["msm_search_machines"]({"archived": True}, _ctx())
    assert search.status == "UNAVAILABLE"
    assert "Không truy vấn được" in search.text


def test_fivem1e_factory_catalog_tool_builds_catalog_client(monkeypatch):
    """Pin the factory classification branch — a catalog tool name yields
    the QA-ETL catalog client. No network: the constructor only stores
    values."""
    monkeypatch.setattr(qa_toolkit, "_CLIENT_CACHE", {})
    env = {
        **FAKE_F5_ENV,
        "FIVEM1E_CATALOG_API_KEY": "  k  ",
        "FIVEM1E_CATALOG_URL": "http://catalog.invalid/",
    }
    client = qa_toolkit._fivem1e_client_factory(env, "get_volume_trend")
    from domain.fivem1e.catalog import CatalogClient

    assert isinstance(client, CatalogClient)


def test_fivem1e_factory_report_tool_builds_capped_web_client(monkeypatch):
    """Non-catalog tools use the report API client capped at 480 rows
    (page_size=240 x max_pages=2, design §3.1) with a rstripped URL."""
    monkeypatch.setattr(qa_toolkit, "_CLIENT_CACHE", {})
    env = {**FAKE_F5_ENV, "QA_FIVEM1E_API_URL": "http://5m1e.invalid/"}
    client = qa_toolkit._fivem1e_client_factory(env, "search_reports")
    from domain.fivem1e.client import Fivem1eClient

    assert isinstance(client, Fivem1eClient)
    assert client.page_size == 240
    assert client.max_pages == 2
    assert client.api_url == "http://5m1e.invalid"


def test_fivem1e_factory_catalog_blank_key_raises():
    with pytest.raises(ValueError) as ei:
        qa_toolkit._fivem1e_client_factory(FAKE_F5_ENV, "get_stale_reports")
    assert str(ei.value) == "FIVEM1E_CATALOG_API_KEY must be set and non-blank"


# --- fix round 1: keyword injection + GuideKB --------------------------------


@pytest.mark.asyncio
async def test_backend_injects_client_by_parameter_name(monkeypatch):
    """The vendored graph injects by PARAMETER NAME
    (``domain/fivem1e/graph/nodes.py:131-141``); a positional client collides
    with fns that take no client (``lookup_department(keyword, limit)`` reads
    a static local dict) or a data param first (``get_step_info(step_id,
    ...)``). Fake heterogeneous registry driven through the real backend."""
    for name, value in FAKE_F5_ENV.items():
        monkeypatch.setenv(name, value)

    seen: dict[str, tuple] = {}
    client = object()  # sentinel factory object

    def fn_a(keyword="", limit=50):       # lookup_department shape: no client
        seen["a"] = (keyword, limit)
        return {"count": 0, "departments": []}

    def fn_b(step_id, catalog=None):      # get_step_info shape: data param first
        seen["b"] = (step_id, catalog)
        return {"rows": []}

    def fn_c(query, kb=None):             # search_guide shape: kb param
        seen["c"] = (query, kb)
        return {"hits": []}

    def fn_d(client, report_id=""):       # standard report-tool shape
        seen["d"] = (client, report_id)
        return {"total": 1, "rows": [{"x": 1}]}

    def fn_e(tb, text=""):                # MSM toolbox shape
        seen["e"] = (tb, text)
        return {"count": 0}

    def fn_f(client, x=""):               # injection names win over args
        seen["f"] = (client, x)
        return {"total": 1, "rows": [{"x": 1}]}

    entries = {
        name: {
            "description": f"fake {name}",
            "parameters": {"type": "object", "properties": {}, "required": []},
            "fn": fn,
        }
        for name, fn in (("a", fn_a), ("b", fn_b), ("c", fn_c),
                         ("d", fn_d), ("e", fn_e), ("f", fn_f))
    }
    fake_module = NS(TOOLS=entries)
    monkeypatch.setattr(qa_toolkit, "_import_vendored", lambda module_name: fake_module)

    spec = dataclasses.replace(
        qa_toolkit.FIVEM1E_SPEC,
        allow=("a", "b", "c", "d", "e", "f"),
        client_factory=lambda env, tool_name: client,
    )
    backends = qa_toolkit.build_backends(spec)

    await backends["f5_a"]({"keyword": "C04", "limit": 5}, _ctx())
    assert seen.get("a") == ("C04", 5)  # no client injected: fn takes none
    await backends["f5_b"]({"step_id": 5}, _ctx())
    assert seen.get("b") == (5, client)
    await backends["f5_c"]({"query": "tạo báo cáo"}, _ctx())
    assert seen.get("c") == ("tạo báo cáo", client)
    await backends["f5_d"]({"report_id": "R1"}, _ctx())
    assert seen.get("d") == (client, "R1")
    await backends["f5_e"]({"text": "t"}, _ctx())
    assert seen.get("e") == (client, "t")
    await backends["f5_f"]({"client": "HACK", "x": 1}, _ctx())
    # the factory object always wins over a same-named arg (belt-and-braces:
    # real schemas are additionalProperties=False and never expose these names)
    assert seen.get("f") == (client, 1)


@pytest.mark.asyncio
async def test_lookup_department_backend_needs_no_client(monkeypatch):
    """Real-vendored pin: ``lookup_department`` reads the static
    local DEPARTMENTS dict (``domain/fivem1e/fields.py:11,156``) — no client
    param, no network. Under the old positional convention it could only
    ever return UNAVAILABLE (TypeError: unexpected positional client)."""
    for name, value in FAKE_F5_ENV.items():
        monkeypatch.setenv(name, value)
    # order-independence: the real factory caches under the f5-web tag with
    # this env's fingerprint; start from an empty cache (same reset as the
    # cache unit tests).
    monkeypatch.setattr(qa_toolkit, "_CLIENT_CACHE", {})

    backends = qa_toolkit.build_backends(qa_toolkit.FIVEM1E_SPEC)
    result = await backends["f5_lookup_department"]({"keyword": ""}, _ctx())
    assert result.status == "VERIFIED"
    assert "departments" in result.text


@pytest.mark.asyncio
async def test_lookup_change_type_backend_needs_no_client(monkeypatch):
    """Mirror pin for the second static-dict tool repaired by the injection
    fix: ``lookup_change_type`` reads the static CHANGE_TYPES dict
    (``domain/fivem1e/fields.py:68,166``) — no client param, no network.
    Fake client_factory: the real fn never receives or uses it."""
    for name, value in FAKE_F5_ENV.items():
        monkeypatch.setenv(name, value)

    spec = dataclasses.replace(
        qa_toolkit.FIVEM1E_SPEC,
        client_factory=lambda env, tool_name: None,
    )
    backends = qa_toolkit.build_backends(spec)
    result = await backends["f5_lookup_change_type"]({"keyword": ""}, _ctx())
    assert result.status == "VERIFIED"
    assert "change_types" in result.text


@pytest.mark.asyncio
async def test_get_step_info_backend_injects_catalog_and_step_id(monkeypatch):
    """Real-vendored pin: ``get_step_info(step_id, catalog=None)``
    has step_id FIRST, so the positional client collided (TypeError:
    multiple values). Hermetic option chosen: fake catalog client through the
    spec's client_factory (same pattern as the scope-note test) — the vendored
    fn and the injection convention are the real ones; no network."""
    for name, value in {**FAKE_F5_ENV, "FIVEM1E_CATALOG_API_KEY": "k"}.items():
        monkeypatch.setenv(name, value)

    class FakeCatalogClient:
        def get(self, view, **params):
            assert view == "step-def"
            return {
                "rows": [
                    {"STEP_ID": "03", "GROUP_STEP_NAME": "Nhóm 03", "TASK_NAMES": "a, b"},
                    {"STEP_ID": "04", "GROUP_STEP_NAME": "Nhóm 04", "TASK_NAMES": "c"},
                ],
                "as_of_date": "2026-12-16",
                "data_status": "OK",
            }

    spec = dataclasses.replace(
        qa_toolkit.FIVEM1E_SPEC,
        client_factory=lambda env, tool_name: FakeCatalogClient(),
    )
    backends = qa_toolkit.build_backends(spec)
    result = await backends["f5_get_step_info"]({"step_id": 3}, _ctx())
    assert result.status == "VERIFIED"
    assert "Nhóm 03" in result.text  # step_id 3 filtered to sid "03"


def test_fivem1e_factory_search_guide_returns_guide_kb(monkeypatch):
    """``search_guide`` gets the real GuideKB (eager, cheap, no
    network; a missing KB root degrades to honest empty hits — vendored)."""
    monkeypatch.setattr(qa_toolkit, "_CLIENT_CACHE", {})
    from domain.fivem1e.kb_guide import GuideKB

    client = qa_toolkit._fivem1e_client_factory(FAKE_F5_ENV, "search_guide")
    assert isinstance(client, GuideKB)


@pytest.mark.asyncio
async def test_search_guide_backend_runs_with_injected_kb(monkeypatch):
    """End-to-end: the real ``search_guide`` fn receives the
    GuideKB under its ``kb`` param; the query runs the real BM25 index over
    ``knowledge/fivem1e/*.md`` (local files, no network). Under the old
    positional convention the call collided on ``query`` (TypeError)."""
    for name, value in FAKE_F5_ENV.items():
        monkeypatch.setenv(name, value)
    # order-independence: the real factory caches the GuideKB under the
    # f5-kb tag with this env's fingerprint; start from an empty cache.
    monkeypatch.setattr(qa_toolkit, "_CLIENT_CACHE", {})

    backends = qa_toolkit.build_backends(qa_toolkit.FIVEM1E_SPEC)
    result = await backends["f5_search_guide"]({"query": "tạo báo cáo mới"}, _ctx())
    assert result.status in ("VERIFIED", "NOT_FOUND")
