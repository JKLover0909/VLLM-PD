# Plan thực hiện — QA Wave 2: tool đọc 5M1E + MSM trong Work agent

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Nối 21 tool đọc 5M1E (`f5_*`) và 10 tool MSM (`msm_*`) vào Work agent qua khuôn `qa_toolkit` phase 1, viết lại rule SYSTEM để hết nhầm miền (follow-up #9).

**Architecture:** Mở rộng `src/api/qa_toolkit.py` với hai `DomainToolkitSpec` mới (FIVEM1E, MSM) tái sử dụng cơ chế spec→catalog→backend đã review. addition: chuẩn hoá registry MSM (`REGISTRY`/`ToolSpec` khác `TOOLS`/dict), factory client theo tool + cache, gating `optional_tools`, inject `_fetcher` API-only cho 3 tool insight MSM (không nhánh Oracle), stub `oracledb`. `register_qa_tools()` nối cả 3 miền sau gate 3 lớp hiện có.

**Tech Stack:** Python (repo), pytest + pytest-asyncio (venv `/tmp/meibook-sdd-venv`), snapshot vendored `agents/agent-platform/agent` (read-only), client vendored dùng `requests`.

**Spec:** `Markdowns/2026-12-17-qa-wave2-5m1e-msm-design.md` (đã duyệt 17/12 — sự kiện xác minh ở §2 spec là đầu vào thật của plan này).

## Global Constraints

- Snapshot `agents/agent-platform/**` read-only (VENDOR.md): không sửa file, không monkey-patch hành vi vendored. Ngoại lệ duy nhất: hook DI `_fetcher` có sẵn của tool MSM insight + stub `oracledb` theo khuôn `_HEAVY_STUB_TOPS` đã duyệt (langgraph precedent).
- Không dùng/nhắc tới đường Oracle ở runtime Meibook: không merge cred `MSM_ORACLE_*`/`ORACLE_*`, insight chỉ đi QA-ETL API.
- Gate 3 lớp không đổi: `CHAT_ENABLED` → `WORK_AGENT_ENABLED` → `QA_UNIFIED_TOOLS_ENABLED=true` + env non-blank theo spec (fail-closed).
- Error discipline phase 1 (Review Focus #4): error/exception upstream không thành VERIFIED, không rò rỉ chi tiết nội bộ; text cố định theo status.
- Phạm vi system-wide, không chuyển danh tính người dùng xuống upstream; câu hỏi personal deflect.
- Test env trên máy này: `/tmp/meibook-sdd-venv/bin/python -m pytest ...` (`scripts/meibook-python` exit 2 — hardcode `/home/jkl`).
- Baseline full suite phase 1: **1138 passed / 37 failed / 15 errors** (toàn bộ environmental/data-local). Wave 2 không được thêm failure mới; số passed tăng bởi test mới.
- Không commit/push/merge khi chưa được người dùng yêu cầu rõ; không restart/recreate stack 8001 khi chưa được phép (guardrail AGENTS.md).
- Không in/log giá trị secret; probe signin ≤ 1 lần/làn (MSM cap 3/600s).
- Env proxy cũ (`MSM_AGENT_*`, `FIVEM1E_AGENT_*`, `ABNORMAL_AGENT_*`) giữ nguyên (follow-up #10 — `domain_proxy` vẫn tiêu thụ).
- Frontend không đổi (label `f5_*`/`msm_*` + chip scope là follow-up #11, deferred).

## Review Focus

1. Import registry MSM khi `oracledb` không có trong image → crash lúc startup wiring. Pin: Task 1 (`test_msm_registry_imports_with_oracledb_stub`).
2. Model hỏi 5M1E nhưng model gọi `abn_*` (hoặc ngược lại) vì SYSTEM nêu cả 3 miền như khả dụng. Pin: Task 3 (`test_system_prompt_pins_wave2_rules`).
3. Insight MSM rơi về Oracle khi QA-ETL chết (regression fail-open) hoặc `_fetcher` không được inject. Pin: Task 2 (`test_insight_uses_injected_fetcher_never_oracle`, `test_insight_fetcher_failure_maps_unavailable`).
4. Mỗi lời gọi tool signin một lần → storm lên KONG/web API. Pin: Task 2 (`test_client_cache_reuses_client_for_same_env`, `test_client_cache_rebuilds_on_env_change`).
5. Env optional blank nhưng tool vẫn expose → tool luôn-fail trong catalog. Pin: Task 1 (`test_optional_tools_hidden_when_env_blank`).
6. Tool `hidden=True` (7 tool 5M1E, gồm toàn bộ 5 tool Tier B) bị loại khỏi catalog → Tier B trống. Pin: Task 1 (`test_fivem1e_catalog_includes_hidden_tools`).

## File Structure

- Modify `src/api/qa_toolkit.py` — toàn bộ adapter: stub `oracledb`, field spec mới, normalizer MSM, 2 spec mới + allowlist, factory theo tool + cache, gating optional, inject `_fetcher`, scope note override, `register_qa_tools`.
- Modify `src/api/work_agent.py` — khối rule trong `SYSTEM` (Task 3).
- Modify `src/api/main.py` — khối `if config.WORK_AGENT_ENABLED:` chuyển sang `register_qa_tools` (Task 3).
- Modify `.env.docker.example` — tài liệu hoá key mới, giá trị trống (Task 4).
- Modify `tests/test_qa_toolkit.py`, `tests/test_qa_work_wiring.py` — test mới + cập nhật cơ học.
- Không tạo file mới nào khác; không đụng snapshot, không đụng frontend, không đụng `domain_proxy.py`.

## Quy ước đặt tên/chuỗi cố định (copy nguyên văn vào code)

- `FIVEM1E_SPEC`: key `"fivem1e"`, prefix `"f5_"`, title `"5M1E · MES MKAC"`, tools_module `"domain.fivem1e.tools"`, env_required `("QA_FIVEM1E_API_URL", "QA_FIVEM1E_USER", "QA_FIVEM1E_PASS")`.
  - scope_note: `"Dữ liệu 5M1E toàn hệ thống (báo cáo thay đổi); không phân quyền theo người dùng Meibook."`
  - scope_note_overrides cho 5 tool catalog (`get_division_workload`, `get_stale_reports`, `get_bottleneck_steps`, `get_step_info`, `get_volume_trend`): `"Số liệu tổng hợp toàn hệ thống từ mart 5M1E (QA-ETL catalog), kèm as_of; không phân quyền theo người dùng Meibook."`
  - optional_tools: 5 tool catalog trên → `("FIVEM1E_CATALOG_API_KEY",)`.
- `MSM_SPEC`: key `"msm"`, prefix `"msm_"`, title `"MSM · Thiết bị đo MES MKAC"`, tools_module `"domain.msm.tools"`, registry_attr `"REGISTRY"`, env_required `("MSM_USER", "MSM_PASSWORD")`.
  - scope_note: `"Dữ liệu thiết bị đo MSM toàn hệ thống; không phân quyền theo người dùng Meibook."`
  - optional_tools: 3 tool insight (`get_executive_report`, `get_urgent_actions`, `get_workload_forecast`) → `("MSM_VIEW_API_KEY",)`.
- Allowlist FIVEM1E (21, **kể cả hidden**): `search_reports`, `get_report_detail`, `get_report_timeline`, `list_reports`, `list_reports_by_step`, `count_reports`, `get_overview`, `lookup_department`, `lookup_change_type`, `get_report_codes`, `find_similar_report`, `summarize_report`, `compare_reports`, `search_guide`, `search_by_field`, `explain_field`, `get_division_workload`, `get_stale_reports`, `get_bottleneck_steps`, `get_step_info`, `get_volume_trend`.
- Allowlist MSM (10): `get_overview`, `search_machines`, `get_machine_detail`, `get_msa_plan`, `find_person`, `get_stuck_items`, `compare_groups`, `get_executive_report`, `get_urgent_actions`, `get_workload_forecast`.
  - **Loại có chủ đích:** `get_calibration_plan` (CALIB_JUDGE_GET_003), `get_alert_recipients` (MSM_USER_EMAIL_GET_001), `get_department_profile` + `list_departments` (PROCESS_PHYSICAL/MACHINE_DEPARTMENT — `lookup.departments` không bắt exception nên fallback không cứu), `get_daily_digest` (MSA_MACHINE_GET_001 + theo người phụ trách), `read_uploaded_certificate` (cần `tb.uploads`/`tb.llm` vision — không có trong bối cảnh Meibook), `check_permission` (danh tính người dùng), `search_docs`/`navigate_page`/toàn bộ `ui.*`/toàn bộ `propose_*` (write).
  - Nhóm "hỗn hợp" `search_machines`/`get_machine_detail` (nhánh `MSM_MACHINE_ARCHIVE_GET_001` bị gate): **chỉ giữ nếu** nhánh phụ fail-closed sạch (Task 2 Step 5); nếu không sạch → loại và cập nhật số pin về 8.
- Chuỗi lỗi upstream được map sang UNAVAILABLE (bổ sung `_UNAVAILABLE_CODES`): `"ORACLE_UNAVAILABLE"` (3 tool insight MSM — `insight_tools.py:26,48,68`), `"catalog_unavailable"` (5 tool catalog 5M1E — `insight.py:77`).
- Env mới trong `.env.docker.example` (giá trị trống except URL): `QA_FIVEM1E_API_URL`, `QA_FIVEM1E_USER`, `QA_FIVEM1E_PASS`, `FIVEM1E_CATALOG_URL=http://192.168.10.139:8765`, `FIVEM1E_CATALOG_API_KEY`, `MSM_VIEW_API_URL=http://192.168.10.139:8765`, `MSM_VIEW_API_KEY`, `MSM_USER`, `MSM_PASSWORD`, `MES_WEB_URL`.

## Xác minh trước khi giao (pre-flight, 17/12 — đã đo thật, không suy)

- **21 tên tool F5** trong allowlist khớp 100% với `domain.fivem1e.tools.TOOLS` (đếm thật: 21; hidden 7: `explain_field, get_bottleneck_steps, get_division_workload, get_stale_reports, get_step_info, get_volume_trend, search_by_field`).
- **10 tên tool MSM** allowlist đều tồn tại trong `domain.msm.tools.REGISTRY` và `kind == "read"` (REGISTRY có 39 entry; 9 write là `propose_*` — loại mặc định vì normalize chỉ nhận read).
- **`MSM_READ_API_IDS` xác nhận đúng 5 mã:** `MSA_JUDGE_GET_001`, `MSM_MACHINE_CALIB_JUDGE_GET_001`, `MSM_MACHINE_CALIB_JUDGE_GET_002`, `MSM_MACHINE_GET_001`, `SLM_USER_GET_001`. Tool bị loại trong allowlist-note đều dùng mã ngoài 5 mã này (`CALIB_JUDGE_GET_003`, `MSM_USER_EMAIL_GET_001`, `PROCESS_PHYSICAL`/`MACHINE_DEPARTMENT`, `MSA_MACHINE_GET_001`) hoặc cần bối cảnh không có (uploads/llm/danh tính) — nhất quán thiết kế §4.
- **Hiện trạng `qa_toolkit.py` cần biết khi sửa:**
  - `_load_registry` (dòng 124-126) đang hard-code `getattr(module, "TOOLS", {})` → phải đổi sang `spec.registry_attr` + áp `normalize_entry`.
  - `tool_catalog(spec)` (dòng 199) chưa nhận `env`; 2 nơi gọi: `ABNORMAL_TOOLS` (dòng 388) và `tests/test_qa_toolkit.py:167` — thêm tham số default `env=None` là tương thích ngược.
  - `_registry_backend` gọi `spec.client_factory(os.environ)` tại dòng 293 → đổi thành `(os.environ, upstream_name)`.
  - **5 chỗ trong `tests/test_qa_toolkit.py` phải cập nhật theo chữ ký factory mới** (không chỉ 2 chỗ gọi trực tiếp): dòng 68, 87 (`_abnormal_client_factory(env)`), dòng 246 (`client_factory=boom` — kiểm tra signature của `boom`), dòng 285 (`lambda _env: FakeClient()`), dòng 311 (`lambda _env: SlowClient()`). Assertion hành vi giữ nguyên.
  - `build_backends` có nhánh `if spec.key == "abnormal"` gắn `open_in_source` (dòng ~381-386): **giữ nguyên** — wave này `open_in_source` chỉ thuộc Abnormal; MSM/5M1E deflect bằng rule SYSTEM (deep link riêng là follow-up, đã ghi trong self-review).

---

### Task 1: qa_toolkit — stub `oracledb`, chuẩn hoá registry, 2 spec mới, catalog

**Files:**
- Modify: `src/api/qa_toolkit.py`
- Test: `tests/test_qa_toolkit.py`

**Interfaces:**
- Consumes: `DomainToolkitSpec`, `_import_vendored`, `_load_registry`, `tool_catalog`, `configured`, `map_result`, `build_backends`, `register_abnormal_tools` (giữ nguyên hành vi); vendored `domain.fivem1e.tools.TOOLS` (entry dict có `parameters`/`description`/`fn`/`hidden`), `domain.msm.tools.REGISTRY` (`ToolSpec(name, description, params, required, kind, fn)`), `domain.fivem1e.catalog.CatalogClient(base_url, api_key, ...)`, `domain.fivem1e.client.Fivem1eClient(username, password, api_url, page_size, max_pages)`, `domain.msm.readonly.readonly_msm_client(username, password)`, `domain.msm.toolbox.Toolbox(client, kb=None)`.
- Produces (Task 2-3 dùng): field spec mới `registry_attr: str = "TOOLS"`, `normalize_entry: Callable[[Any], dict | None] | None = None`, `optional_tools: Mapping[str, tuple[str, ...]]`, `scope_note_overrides: Mapping[str, str]`, `extra_kwargs: Callable[[Mapping[str, str], str], dict] | None = None` (default `field(default_factory=dict)`/`None` cho dataclass frozen); chữ ký `client_factory(env, tool_name)`; `tool_catalog(spec, env=None)`; `_msm_normalize_entry(entry) -> dict | None`; hằng số `FIVEM1E_SPEC`, `MSM_SPEC`, `FIVEM1E_TOOLS`, `MSM_TOOLS`, `QA_SPECS`.

- [ ] **Step 1: Viết test thất bại** — thêm vào `tests/test_qa_toolkit.py` (theo khuôn phase 1: `_set_env`/`_del_env` monkeypatch, FAKE_ENV mở rộng):

```python
FAKE_F5_ENV = {"QA_FIVEM1E_API_URL": "http://5m1e.invalid", "QA_FIVEM1E_USER": "svc", "QA_FIVEM1E_PASS": "x"}
FAKE_MSM_ENV = {"MSM_USER": "svc", "MSM_PASSWORD": "x"}

def test_oracledb_in_stub_tops():
    assert "oracledb" in qa_toolkit._HEAVY_STUB_TOPS

def test_msm_registry_imports_with_oracledb_stub():
    mod = qa_toolkit._import_vendored("domain.msm.tools")
    assert "get_overview" in mod.REGISTRY

def test_msm_normalize_entry_shape_and_kind_filter():
    # ToolSpec(read) -> {"name","description","parameters":{"type":"object",
    #   "properties":...,"required":...},"fn"}; ToolSpec(write) -> None
    ...

def test_fivem1e_catalog_counts_and_prefix():
    # đủ key catalog → 21 tool (FAKE_F5_ENV không có key sẽ chỉ ra 16 — xem test_optional_tools)
    tools = qa_toolkit.tool_catalog(qa_toolkit.FIVEM1E_SPEC,
                                    env={**FAKE_F5_ENV, "FIVEM1E_CATALOG_API_KEY": "k"})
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
    with_key = qa_toolkit.tool_catalog(qa_toolkit.FIVEM1E_SPEC,
                                       env={**FAKE_F5_ENV, "FIVEM1E_CATALOG_API_KEY": "k"})
    assert len(with_key) == 21

def test_msm_catalog_counts_and_insight_gating():
    env = FAKE_MSM_ENV
    assert len(qa_toolkit.tool_catalog(qa_toolkit.MSM_SPEC, env=env)) == 7
    assert len(qa_toolkit.tool_catalog(qa_toolkit.MSM_SPEC, env={**env, "MSM_VIEW_API_KEY": "k"})) == 10

@pytest.mark.parametrize("name", ["QA_FIVEM1E_API_URL", "QA_FIVEM1E_USER", "QA_FIVEM1E_PASS"])
def test_fivem1e_factory_rejects_blank_env(name):
    env = dict(FAKE_F5_ENV); env[name] = "  "
    with pytest.raises(ValueError) as ei:
        qa_toolkit._fivem1e_client_factory(env, "search_reports")
    assert "QA_FIVEM1E_*" in str(ei.value)

def test_msm_factory_rejects_blank_env():
    with pytest.raises(ValueError):
        qa_toolkit._msm_client_factory({"MSM_USER": "", "MSM_PASSWORD": "x"}, "get_overview")
```

- [ ] **Step 2: Chạy test xác nhận thất bại** — Run: `/tmp/meibook-sdd-venv/bin/python -m pytest tests/test_qa_toolkit.py -q`. Expected: FAIL (spec/field chưa tồn tại).
- [ ] **Step 3: Hiện thực trong `src/api/qa_toolkit.py`:**
  - `"oracledb"` vào `_HEAVY_STUB_TOPS`. Nếu chuỗi import `domain.msm.tools` trong venv/container lộ thêm dep nặng khác → thêm top-level name vào whitelist (cơ chế đã duyệt); không che `ModuleNotFoundError` ngoài whitelist.
  - `DomainToolkitSpec` thêm 5 field mới (default như Interfaces; dùng `dataclasses.field(default_factory=dict)`).
  - `_load_registry(spec)`: đọc `getattr(module, spec.registry_attr)`; áp `spec.normalize_entry` nếu có (None → bỏ qua); kết quả là dict `{name: {"description","parameters","fn"}}` đã chuẩn hoá.
  - `_msm_normalize_entry(entry)`: entry là `ToolSpec`; `kind != "read"` → None; ngược lại trả `{"description": entry.description, "parameters": {"type": "object", "properties": entry.params or {}, "required": entry.required or []}, "fn": entry.fn}` (khớp `_fn` tại `domain/msm/tools/registry.py:79-81`).
  - `tool_catalog(spec, env=None)`: `env=None` → `os.environ`; bỏ qua tool có tên trong `spec.optional_tools` khi bất kỳ env của nó blank.
  - `client_factory` đổi chữ ký thành `(env, tool_name)`; `_abnormal_client_factory(env, tool_name)` bỏ qua `tool_name` (cập nhật **5 chỗ** trong `tests/test_qa_toolkit.py` theo danh sách ở mục "Xác minh trước khi giao" — cập nhật cơ học, assertion giữ nguyên).
  - `_fivem1e_client_factory(env, tool_name)`: guard blank `QA_FIVEM1E_*` → `ValueError("QA_FIVEM1E_* must be set and non-blank")` (tin nhắn cố định, không chứa giá trị); tool thuộc 5 tool catalog → `CatalogClient(base_url=env.get("FIVEM1E_CATALOG_URL") or None, api_key=<guard blank FIVEM1E_CATALOG_API_KEY> ValueError)`; còn lại → `Fivem1eClient(username, password, api_url=QA_FIVEM1E_API_URL.rstrip("/"), page_size=240, max_pages=2)` (spec §3.1: cap dòng).
  - `_msm_client_factory(env, tool_name)`: guard blank `MSM_USER`/`MSM_PASSWORD` → `ValueError("MSM_USER/MSM_PASSWORD must be set and non-blank")`; trả `Toolbox(readonly_msm_client(username, password))` (import qua `_import_vendored`; KB mặc định an toàn — `kb.py:240` guard `root.exists()`).
  - Hằng `FIVEM1E_SPEC`, `MSM_SPEC` (giá trị copy nguyên văn từ "Quy ước đặt tên" ở trên), `FIVEM1E_TOOLS = tool_catalog(FIVEM1E_SPEC)`, `MSM_TOOLS = tool_catalog(MSM_SPEC)`, `QA_SPECS = (ABNORMAL_SPEC, FIVEM1E_SPEC, MSM_SPEC)`.
- [ ] **Step 4: Verify Step 2 pass** — cùng command; toàn bộ test file phải PASS (kể cả test phase 1 sau cập nhật cơ học).
- [ ] **Step 5: Verify thật trong venv** — Run: `/tmp/meibook-sdd-venv/bin/python -c "from src.api import qa_toolkit; print(len(qa_toolkit.FIVEM1E_TOOLS), len(qa_toolkit.MSM_TOOLS))"` (env trống → expect `16 7`). Expected in ra đúng vậy.

---

### Task 2: backend — cache client, inject `_fetcher` API-only, scope note, error codes

**Files:**
- Modify: `src/api/qa_toolkit.py`
- Test: `tests/test_qa_toolkit.py`

**Interfaces:**
- Consumes: Task 1 (`FIVEM1E_SPEC`, `MSM_SPEC`, `tool_catalog`, `_load_registry`, field spec); vendored `domain.msm.insight.view_api.ViewApiClient(base_url, api_key)` (callable 0-arg `fetch_all_views` → dict 4 view + `_source`; raise `ViewApiUnavailable ⊂ OracleUnavailable`); hook `_fetcher` của `insight_tools.py:15,30,52`.
- Produces: `_get_cached_client(cache_key, fingerprint, build) -> Any`; `_msm_api_fetcher(env) -> Callable[[], dict]`; `_registry_backend` honour `spec.extra_kwargs` + `spec.scope_note_overrides`; `_UNAVAILABLE_CODES` mở rộng.

- [ ] **Step 1: Viết test thất bại:**

```python
def test_client_cache_reuses_client_for_same_env(monkeypatch):
    calls = {"n": 0}
    def build(): calls["n"] += 1; return object()
    a = qa_toolkit._get_cached_client(("k", "web"), ("v1",), build)
    b = qa_toolkit._get_cached_client(("k", "web"), ("v1",), build)
    assert a is b and calls["n"] == 1

def test_client_cache_rebuilds_on_env_change():
    ...  # fingerprint đổi -> build chạy lại, instance mới

@pytest.mark.asyncio
async def test_insight_uses_injected_fetcher_never_oracle(monkeypatch):
    # monkeypatch domain.msm.insight.oracle_views.fetch_all_views = boom (AssertionError)
    # env MSM đủ + MSM_VIEW_API_KEY; monkeypatch ViewApiClient -> fake trả 4 view rỗng hợp lệ
    # gọi backend msm_get_urgent_actions với args hợp lệ -> VERIFIED/NOT_FOUND (không phải ERROR do boom)
    ...

@pytest.mark.asyncio
async def test_insight_fetcher_failure_maps_unavailable(monkeypatch):
    # fake fetcher raise ViewApiUnavailable("down") -> tool trả {"error": "ORACLE_UNAVAILABLE", ...}
    # -> map_result: status UNAVAILABLE, message cố định, không lộ chi tiết
    ...

@pytest.mark.parametrize("code", ["ORACLE_UNAVAILABLE", "catalog_unavailable"])
def test_new_unavailable_codes_map_to_unavailable(code):
    r = qa_toolkit.map_result(qa_toolkit.MSM_SPEC, {"error": code})
    assert r.status == "UNAVAILABLE"

def test_scope_note_override_applied():
    # backend f5_get_volume_trend (env có catalog key) -> details["scope_note"] là chuỗi override Tier B
    ...

@pytest.mark.asyncio
async def test_mixed_tool_archive_branch_fails_clean(monkeypatch):
    # fake client: rows(MSM_MACHINE_ARCHIVE_GET_001) raise Exception
    # -> backend msm_get_machine_detail trả UNAVAILABLE (không crash, không VERIFIED)
    ...
```

- [ ] **Step 2: Chạy test xác nhận thất bại** — Run: `/tmp/meibook-sdd-venv/bin/python -m pytest tests/test_qa_toolkit.py -q`. Expected: FAIL.
- [ ] **Step 3: Hiện thực:**
  - Cache: `_CLIENT_CACHE: dict[tuple, tuple[tuple[str, ...], Any]]` + `_CLIENT_LOCK = threading.Lock()`; `_get_cached_client(cache_key, fingerprint, build)`: hit + fingerprint khớp → trả instance cũ; miss/khớp → **build ngoài lock** (signin là network call), lưu lại với fingerprint mới. Factory của cả 3 spec dùng cache: key `(spec.key, tag)` với tag `"abnormal"`/`"f5-web"`/`"f5-catalog"`/`"msm-tb"`; fingerprint = tuple giá trị đã strip của toàn bộ env tên factory đọc.
  - `_msm_api_fetcher(env)`: guard blank `MSM_VIEW_API_KEY` → `ValueError`; import `_import_vendored("domain.msm.insight.view_api")`; trả `ViewApiClient(base_url=env.get("MSM_VIEW_API_URL") or None, api_key=key).fetch_all_views` (bound method — TTL 300s内置; `base_url=None` → fallback config env, nhưng `.env.docker` luôn set override).
  - `MSM_SPEC.extra_kwargs = lambda env, tool_name: {"_fetcher": _msm_api_fetcher(env)} if tool_name in {"get_executive_report","get_urgent_actions","get_workload_forecast"} else {}`.
  - `_registry_backend`: sau `configured` check, gọi `entry["fn"](client, **args, **extra_kwargs)`; exception (gồm ValueError từ extra_kwargs) → UNAVAILABLE cố định như hiện tại; khi `map_result` trả VERIFIED và `upstream_name` trong `spec.scope_note_overrides` → thay `result.details["scope_note"]`.
  - `_UNAVAILABLE_CODES |= {"ORACLE_UNAVAILABLE", "catalog_unavailable"}`.
- [ ] **Step 4: Verify Step 2 pass** — cùng command.
- [ ] **Step 5: Verify nhánh archive của tool hỗn hợp** — đọc `domain/msm/tools/read.py:38-131`: xác nhận `search_machines(archived=True)`/`get_machine_detail` khi ARCHIVE bị gate ném exception → backend trả UNAVAILABLE sạch (test `test_mixed_tool_archive_branch_fails_clean` pin). Nếu phát hiện đường nào trả dữ liệu gây hiểu lầm (vd bắt lỗi rồi trả `{"total": 0}`) → **loại 2 tool khỏi allowlist MSM** (số pin còn 8) + ghi chú vào spec §7.3; ngược lại giữ nguyên.
- [ ] **Step 6: Verify `find_person`** — trace helper mà `read.py:252` gọi (expect `SLM_USER_GET_001` — có trong allowlist). Nếu helper chạm mã bị gate → loại `find_person` khỏi allowlist (số pin còn 9 hoặc 8 theo Step 5) + ghi chú. Kết quả ghi vào ledger.

---

### Task 3: wiring đa miền + SYSTEM prompt

**Files:**
- Modify: `src/api/qa_toolkit.py`, `src/api/main.py`, `src/api/work_agent.py`
- Test: `tests/test_qa_work_wiring.py`

**Interfaces:**
- Consumes: `QA_SPECS`, `configured`, `tool_catalog`, `build_backends` (Task 1-2); `work_agent.register_tools`, `work_agent.configure` (khuôn phase 1).
- Produces: `register_qa_tools(work, *, enabled, env=None, specs=QA_SPECS) -> dict[str, Backend]`; `register_abnormal_tools` giữ nguyên chữ ký (wrapper `specs=(ABNORMAL_SPEC,)`); khối wiring `main.py` mới.

- [ ] **Step 1: Viết test thất bại** — thêm vào `tests/test_qa_work_wiring.py` (dùng fixture `registry` cách ly + fake work module theo khuôn phase 1):

```python
def test_register_qa_tools_multi_spec(registry, monkeypatch):
    # set env đủ cả 3 miền -> registered names chứa abn_*, f5_*, msm_*; backends merge 3 miền
def test_register_qa_tools_per_domain_gating(registry, monkeypatch):
    # chỉ set env fivem1e -> chỉ f5_* được đăng ký; abn_*/msm_* không
def test_register_qa_tools_flag_off(registry, monkeypatch):
    # enabled=False -> {} và không tool nào đăng ký (kể cả env đủ)
def test_register_abnormal_tools_still_works(registry, monkeypatch):
    # wrapper phase 1: hành vi cũ không đổi (6 abn_* keys trong backends)
def test_system_prompt_pins_wave2_rules():
    assert "f5_" in work_agent.SYSTEM and "msm_" in work_agent.SYSTEM
    assert "toàn hệ thống" in work_agent.SYSTEM
    assert "chưa tích hợp" in work_agent.SYSTEM
    assert "QA/QMS chưa tích hợp" not in work_agent.SYSTEM   # bullet mâu thuẫn đã bị thay
```

- [ ] **Step 2: Chạy test xác nhận thất bại** — Run: `/tmp/meibook-sdd-venv/bin/python -m pytest tests/test_qa_work_wiring.py -q`. Expected: FAIL.
- [ ] **Step 3: Hiện thực:**
  - `qa_toolkit.register_qa_tools(work, *, enabled, env=None, specs=QA_SPECS)`: loop spec; `not enabled` hoặc `not configured(spec, env)` → skip; `work.register_tools(tool_catalog(spec, env))` + merge `build_backends(spec)`; trả `{}` khi không spec nào đăng ký. `register_abnormal_tools(work, *, enabled, env=None)` → wrapper gọi `register_qa_tools` với `specs=(ABNORMAL_SPEC,)` (test phase 1 không phải sửa assertion).
  - `main.py` (~4531): thay lời gọi `register_abnormal_tools` bằng `register_qa_tools(work_agent, enabled=config.QA_UNIFIED_TOOLS_ENABLED)`; cập nhật comment 2 dòng trên ("Abnormal first" → mô tả 3 miền, each domain registers only when its env is complete).
  - `work_agent.py` SYSTEM — **thay nguyên văn** 3 bullet (dòng ~72-78 hiện tại: "QA/QMS chưa tích hợp...", "Dữ liệu Abnormal/5M1E/MSM...", "Câu hỏi mang tính cá nhân...") bằng:

```
- Dữ liệu QA (báo cáo bất thường `abn_*`, 5M1E `f5_*`, thiết bị đo MSM `msm_*`)
  là toàn hệ thống, không phân quyền theo người xem; luôn nêu rõ phạm vi này
  khi trình bày số liệu và giữ nguyên mốc as_of nếu kết quả có.
- Mỗi miền chỉ trả lời đúng miền mình: `abn_*` cho báo cáo bất thường/phiếu
  QMS, `f5_*` cho báo cáo thay đổi 5M1E, `msm_*` cho thiết bị đo/hiệu chuẩn/MSA.
  Không dùng dữ liệu miền này để trả lời câu hỏi miền khác; miền được hỏi chưa
  có tool thì nói rõ chưa tích hợp và gợi ý mở hệ thống gốc.
- Câu hỏi mang tính cá nhân (báo cáo của tôi, máy tôi phụ trách, việc tôi cần
  duyệt) không trả lời được bằng dữ liệu toàn hệ thống: nói rõ giới hạn và
  dùng `abn_open_in_source` hoặc gợi ý mở hệ thống gốc tương ứng miền.
```

- [ ] **Step 4: Verify Step 2 pass + test phase 1 không đổi** — Run: `/tmp/meibook-sdd-venv/bin/python -m pytest tests/test_qa_work_wiring.py tests/test_qa_toolkit.py tests/test_work_agent.py tests/test_work_tools.py -q`. Expected: PASS toàn bộ.
- [ ] **Step 5: Verify wiring thật trong container** — KHÔNG restart stack (chưa được phép). Chỉ verify tĩnh: `docker exec meibook-web python -c "from src.api import config, qa_toolkit; print(config.QA_UNIFIED_TOOLS_ENABLED, qa_toolkit.configured(qa_toolkit.FIVEM1E_SPEC), qa_toolkit.configured(qa_toolkit.MSM_SPEC))"` — code trong image là bản mount `./src` (thay đổi có hiệu lực với process mới; process hiện tại chạy code cũ → output chỉ dùng đối chiếu env, không kết luận wiring). Ghi chú: smoke thật để Task 4, sau khi người dùng cho phép restart.

---

### Task 4: env example + docs + full suite + báo cáo

**Files:**
- Modify: `.env.docker.example`
- Test: (không mới — chạy suite)

**Interfaces:**
- Consumes: toàn bộ Task 1-3.
- Produces: báo cáo cuối cho người dùng (danh sách file đổi, kết quả test, hướng dẫn smoke khi được phép).

- [ ] **Step 1: Cập nhật `.env.docker.example`** — thêm block mới ngay sau khối `QA_ABNORMAL_*` hiện tại, comment tiếng Việt theo giọng các khối xung quanh:

```
# Unified QA wave 2: 5M1E web API (tier A) + catalog 5M1E/MSM insight (QA-ETL).
# QA_FIVEM1E_API_URL=
QA_FIVEM1E_USER=
QA_FIVEM1E_PASS=
FIVEM1E_CATALOG_URL=http://192.168.10.139:8765
FIVEM1E_CATALOG_API_KEY=
MSM_VIEW_API_URL=http://192.168.10.139:8765   # URL QA-ETL thật (default vendored 192.168.10.14:8765 đã chết — không dùng)
MSM_VIEW_API_KEY=
MSM_USER=
MSM_PASSWORD=
MES_WEB_URL=
```

  (URL trong example theo precedent `MMS_VIEW_API_URL` — precedent đã để URL thật trong example; giữ `MSM_VIEW_API_URL` ở default vendored kèm comment cảnh báo, hoặc đặt `http://192.168.10.139:8765` nếu muốn nhất quán — người thực hiện chọn một và ghi lý do vào ledger, mặc định: đặt URL thật `192.168.10.139:8765`.)

- [ ] **Step 2: Suite targeted** — Run: `/tmp/meibook-sdd-venv/bin/python -m pytest tests/test_qa_toolkit.py tests/test_qa_work_wiring.py tests/test_domain_proxy.py -q`. Expected: PASS toàn bộ.
- [ ] **Step 3: Full backend suite** — Run: `/tmp/meibook-sdd-venv/bin/python -m pytest tests/ -q --continue-on-collection-errors --ignore=tests/test_mes_integration.py --ignore=tests/test_mkac_pipeline.py` (cờ `--continue-on-collection-errors` bắt buộc: không có nó suite abort ở collection với đúng 15 `ModuleNotFoundError` environmental — chính là 15 errors của baseline; đã xác minh khi chạy Task 4). Expected: PASS tăng lên (thêm test mới), FAILED/ERROR **không vượt baseline 37/15** và không có failure mới ở các đường dẫn wave 2 chạm (so từng failure với baseline phase 1).
- [ ] **Step 4: Không commit** — báo cáo người dùng: danh sách file đã đổi, kết quả Step 2-3, các quyết định phát sinh (Task 2 Step 5/6: giữ hay loại tool hỗn hợp/find_person), nhắc 3 việc chờ người dùng: (1) cho phép restart stack 8001 để smoke (cờ on/off), (2) quyền commit, (3) quyết định chỗ đứng của `agents/agent-platform/knowledge/msm/faq/api-reference.md` (giữ untracked hay dời ra `Markdowns/`).

## Tự kiểm (self-review đã chạy)

- **Phủ spec:** §3 Goals 1-8 → Task 1 (spec+catalog+cap dòng+gating), Task 2 (cache, fetcher API-only, error codes, scope note), Task 3 (wiring, SYSTEM), Task 4 (env example, suite, báo cáo); non-goals §4 nằm trong constraint (không sửa snapshot, không Oracle, không frontend). Mục "deep link MSM/5M1E" (§3.6): wave này giữ khuôn `abn_open_in_source` + rule deflect đa miền trong SYSTEM — deep link riêng cho MSM/5M1E là follow-up (ghi vào báo cáo Task 4).
- **Step scan:** mỗi step một hành động; các bước "builder quyết" (Task 2 Step 5/6, Task 4 Step 1 URL) đều có quy tắc quyết định rõ + nơi ghi kết quả.
- **Type nhất quán:** `register_qa_tools(work, *, enabled, env=None, specs=...)`; `client_factory(env, tool_name)`; `tool_catalog(spec, env=None)`; `_get_cached_client(cache_key, fingerprint, build)`; `_msm_api_fetcher(env)` — dùng nhất quán giữa Task 1-3.
- **Review Focus:** cả 6 mục đều có test ở task sở hữu (đã ghi tên test từng dòng).
- **Tỉ lệ:** plan ~ dài hơn spec vì chở allowlist exact + chuỗi cố định + chữ ký — phần còn lại là bước kiểm chứng, không phải transcript code.
