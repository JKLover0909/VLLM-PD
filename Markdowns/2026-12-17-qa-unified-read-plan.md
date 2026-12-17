# Kế hoạch: gộp agent QA (MSM, 5M1E, Abnormal) vào Work — pha 1, chỉ đọc

> **Dành cho worker:** BẮT BUỘC dùng sub-skill superpowers:executing-plans hoặc superpowers:subagent-driven-development để triển khai từng task. Các bước dùng ký hiệu checkbox (`- [ ]`) để theo dõi.
>
> Lưu ý lệch chuẩn có chủ đích: (1) tài liệu kế hoạch đặt trong `Markdowns/` theo quy ước tài liệu của repo, không phải `docs/superpowers/plans/`; (2) các bước **không commit** — `AGENTS.md` §9 cấm tự ý commit khi chưa được yêu cầu; người duyệt sẽ commit sau.

**Mục tiêu:** Bring ba agent QA (MSM, 5M1E, Abnormal) vào một giao diện Work duy nhất ở phạm vi **chỉ đọc**, không truyền danh tính người dùng xuống upstream, và dán nhãn phạm vi dữ liệu "toàn hệ thống".

**Kiến trúc:** Work agent của Meibook (`src/api/work_agent.py`) là vòng LLM duy nhất. Một lớp adapter chung `src/api/qa_toolkit.py` nhập **tool implementation** của từng domain từ bản vendored `agents/agent-platform/agent` (làm gương `src/api/work_mms.py`), gọi client chỉ đọc có sẵn của upstream (`readonly_abnormal_client`), map kết quả sang `ToolResult` của Work kèm nhãn phạm vi. Ba file proxy trùng lặp được gộp thành `src/api/domain_proxy.py` tham số hoá.

**Tech stack:** Python 3.10 (môi trường `scripts/meibook-python`), FastAPI, pytest, httpx; import trực tiếp package `domain.*` từ snapshot vendored (read-only, mount `:ro` trong container).

**Spec:** Khung đã duyệt trong hội thoại 2026-12-16/17 (tóm tắt ở mục "Bối cảnh đã chốt" dưới đây).

## Bối cảnh đã chốt (trích từ phê duyệt của người dùng)

- Phạm vi **chỉ đọc**; không có thao tác ghi trong pha này.
- Meibook **không** truyền danh tính người dùng xuống upstream ⇒ mọi số liệu là **toàn hệ thống**; UI phải dán nhãn; câu hỏi theo-user phải từ chối + đưa liên kết về hệ thống gốc.
- Abnormal upstream là read-only thật (không tool ghi; confirm/cancel của nó là giả — xem `domain/abnormal/service.py:582-603`).
- Thứ tự ưu tiên: Abnormal trước (ít bẫy nhất), rồi 5M1E, rồi MSM (MSM chờ upstream mở allowlist đọc — **ngoài phạm vi kế hoạch này**).

## Global Constraints (ràng buộc toàn cục)

- Không sửa `agents/agent-platform/**` (snapshot read-only theo `VENDOR.md:38-45`); chỉ import.
- Không chạy lệnh Docker; không thao tác Production. Kiểm thử bằng `scripts/meibook-python -m pytest ...` trong worktree Dev.
- Không commit/merge/push nếu người dùng chưa yêu cầu rõ (`AGENTS.md` §9).
- Tên tool trong Work bắt buộc có tiền tố domain (`abn_`, sau này `f5_`, `msm_`); `additionalProperties=False` trong schema; `guest_allowed=False` cho mọi tool QA.
- Secret chỉ đọc từ env (`QA_ABNORMAL_*`); không hard-code; không ghi credential vào log.
- Kết quả lỗi của upstream không được lộ chi tiết nội bộ xuống model/UI (chỉ nhãn trạng thái + thông điệp cố định).
- Python host: `scripts/meibook-python`; test targeted trước, suite đầy đủ trước khi nghiệm thu: `scripts/meibook-python -m pytest tests/ -q --ignore=tests/test_mes_integration.py --ignore=tests/test_mkac_pipeline.py`.

## Review Focus (năm dạng lỗi dễ cắn nhất, mỗi dòng được ghim bởi test của task sở hữu)

1. Gộp proxy làm đổi ánh xạ sự kiện SSE → câu trả lời vỡ/loss nội dung. Ghim bằng test stream tham số hoá cho cả 3 domain (Task 1).
2. Route `actions/confirm|cancel` hoặc `forms/submit` lộ ra cho Abnormal/5M1E (confirm giả của Abnormal) → người dùng bấm và tưởng đã ghi. Ghim bằng test khoá danh sách route (Task 1).
3. Import `qa_toolkit` sập lúc khởi động app nếu thiếu dep hoặc thiếu env → app chết toàn bộ. Ghim bằng test import module khi chưa cấu hình + `configured()` trả False (Task 2).
4. Dict lỗi của upstream (`{"error": ...}`) hoặc exception HTTP bị map thành VERIFIED → bịa thành công. Ghim bằng test `map_result` mọi nhánh lỗi (Task 2).
5. Nhãn phạm vi thiếu trong summary → người dùng tưởng dữ liệu là cá nhân. Ghim bằng test `details['scope']` flowing vào `work_tools` (Task 3).

---

### Task 1: Gộp ba proxy thành `src/api/domain_proxy.py`

**Files:**
- Create: `src/api/domain_proxy.py`
- Delete: `src/api/msm_agent.py`, `src/api/fivem1e_agent.py`, `src/api/abnormal_agent.py`
- Modify: `src/api/main.py` (dòng import ~196-201, wiring ~4437-4444)
- Test: `tests/test_domain_proxy.py` (thay `tests/test_msm_agent.py`, `tests/test_fivem1e_agent.py`, `tests/test_abnormal_agent.py` — xoá 3 file này)

**Interfaces:**
- Produces:
  - `ProxyUnavailable(RuntimeError)`
  - `ProxySpec(prefix: str, title: str, auth_code: str, not_configured_code: str, caps: frozenset[str])` — `caps` ⊆ `{"actions", "forms", "lookup"}`
  - `MSM: DomainProxy`, `FIVEM1E: DomainProxy`, `ABNORMAL: DomainProxy` — các singleton đã khai báo spec
  - `DomainProxy.router: APIRouter` (prefix `/<msm|fivem1e|abnormal>`), `DomainProxy.sessions`, `DomainProxy.set_employee_verifier(verify: Callable[[str], object])`
  - `load_config(spec: ProxySpec, env: Mapping[str,str] | None = None) -> ProxyConfig`
  - `to_meibook_event(event: dict) -> dict | None`
- Consumes: không có (task gốc).

Hành vi phải giữ nguyên từng chi tiết so với bản hiện tại (đã đọc kỹ 3 file): fail-closed khi thiếu env; strip `/` cuối base_url; password không lộ trong `repr`; cache một JWT, re-login đúng một lần khi gặp 401; thread per session có eviction LRU 500; mapping SSE `answer/token/done/error/plan/tool_start/tool_end/label` → `token/done/error/meta`; stream trả lỗi `LLM_BUSY` cho 409/503; `stop` trả 204 kể cả khi không có thread.

Khác biệt duy nhất được phép: route chỉ đăng ký khi `caps` chứa quyền tương ứng (`actions` → `/actions/{id}/confirm|cancel`, `forms` → `/forms/submit`, `lookup` → `/lookup`). MSM giữ cả ba; FIVEM1E và ABNORMAL không có gì ngoài `/query/stream` + `/query/stop` — đây chính là "chặn confirm giả" ở tầng Meibook.

- [ ] **Step 1: Viết test thất bại** — `tests/test_domain_proxy.py`, tham số hoá theo 3 spec. Các test bắt buộc (tên + assertion chính):
  - `test_load_config_fails_closed_when_key_missing[spec]`: thiếu một trong `*_AGENT_BASE/USER/PASS` → `pytest.raises(ProxyUnavailable)`.
  - `test_load_config_strips_slash_and_hides_password[spec]`: `cfg.base_url` không có `/` cuối; `"secret" not in repr(cfg)`.
  - `test_token_fetched_once_then_reused[spec]`: handler đếm số lần gọi `/agent/login` == 1 khi gọi `_send` hai lần.
  - `test_post_relogin_once_on_401[spec]`: handler trả 401 rồi 200; kết quả cuối 200; số lần login == 2.
  - `test_to_meibook_event_maps_vocabulary[spec]`: `{"type":"answer","text":"x"}` → `{"type":"token","content":"x"}`; `tool_start` có `label` → meta giữ label.
  - `test_stream_happy_path[spec]`: SSE上游 phát `answer` + `done` → stream của Meibook chứa `token` và `done`.
  - `test_stream_auth_error_code[spec]`: 401 → event `error` với `code == spec.auth_code`.
  - `test_thread_binding_lru[spec]`: bind 501 session → thread cũ nhất bị eviction.
  - `test_confirm_forms_lookup_routes_gated[spec]`: với FIVEM1E/ABNORMAL, `POST /{prefix}/actions/x/confirm`, `/forms/submit`, `GET /{prefix}/lookup` đều 404; với MSM cả ba tồn tại trong `router.routes` (kiểm tra bằng danh sách path, không cần gọi upstream).
- [ ] **Step 2: Chạy test xác nhận thất bại** — Run: `scripts/meibook-python -m pytest tests/test_domain_proxy.py -q`. Expected: FAIL (module chưa tồn tại).
- [ ] **Step 3: Hiện thực `src/api/domain_proxy.py`** — Một lớp `DomainProxy` nhận `ProxySpec`; toàn bộ logic copy có chủ đích từ `msm_agent.py` (file đầy đủ nhất: có `_post`, `_open_stream`, `_thread_for`, `_forward_action`, `submit_form`, `lookup`), đổi tên class trung tính (`TokenCache`, `Sessions`). Khai báo 3 singleton ở cuối module. `main.py`: thay 3 import cũ bằng `from src.api import domain_proxy`; thay 6 dòng wiring cũ bằng `domain_proxy.set_employee_verifier(verify_mkac_employee)` + 3 lần `app.include_router(domain_proxy.<X>.router)`.
- [ ] **Step 4: Chạy test xác nhận pass** — Run: `scripts/meibook-python -m pytest tests/test_domain_proxy.py tests/test_query_stream*.py -q`. Expected: PASS.
- [ ] **Step 5: Chạy suite backend mặc định** — Run: `scripts/meibook-python -m pytest tests/ -q --ignore=tests/test_mes_integration.py --ignore=tests/test_mkac_pipeline.py`. Expected: PASS (không test nào khác được phép phụ thuộc 3 module cũ; nếu có, sửa call-site theo Interfaces ở trên).
- [ ] **Step 6: Không commit** (theo Global Constraints); báo người dùng.

---

### Task 2: Lớp adapter chung `src/api/qa_toolkit.py` + spec Abnormal

**Files:**
- Create: `src/api/qa_toolkit.py`
- Test: `tests/test_qa_toolkit.py`

**Interfaces:**
- Consumes: `src.api.work_agent.Tool`, `ToolResult`; snapshot vendored: `domain.abnormal.tools` (registry `TOOLS`), `domain.abnormal.readonly.readonly_abnormal_client`, `domain.abnormal.models.make_direct_url`.
- Produces:
  - `QA_TOOL_TIMEOUT = 30.0`, `MAX_RESULT_CHARS = 12000`
  - `DomainToolkitSpec(key: str, prefix: str, title: str, scope_note: str, tools_module: str, allow: tuple[str, ...], env_required: tuple[str, ...], client_factory: Callable[[Mapping[str,str]], Any])`
  - `ABNORMAL_SPEC: DomainToolkitSpec` — `key="abnormal"`, `prefix="abn_"`, `title="Abnormal · MES MKAC"`, `tools_module="domain.abnormal.tools"`, `allow=("search_reports","get_report_detail","get_statistics","get_stuck_reports","lookup_process")`, `env_required=("QA_ABNORMAL_API_URL","QA_ABNORMAL_USER","QA_ABNORMAL_PASS")`
  - `configured(spec, env=None) -> bool`
  - `tool_catalog(spec) -> tuple[Tool, ...]` — mỗi Tool: `name=prefix+ten`, `guest_allowed=False`, `argument_schema` copy từ registry + `additionalProperties=False`
  - `build_backends(spec) -> dict[str, Backend]` — mỗi backend: `async def run(args, ctx) -> ToolResult`
  - `map_result(spec, data: Any) -> ToolResult`
  - `ABNORMAL_TOOLS: tuple[Tool, ...]`

Quy tắc `map_result` (đây là phần duy nhất có thuật toán, ghi rõ):
- `data` không phải dict → `ERROR`, "Kết quả không hợp lệ."
- `data.get("error")` tồn tại → `UNAVAILABLE` nếu error ∈ `{"UNAVAILABLE","TIMEOUT","AUTH","UPSTREAM"}`, ngược lại `ERROR`; text là thông điệp cố định, **không** nhét nội dung error gốc.
- Không có error và (`total == 0` hoặc có ít nhất một danh sách kết quả và mọi danh sách đó đều rỗng) → `NOT_FOUND`, "Không tìm thấy ...". (Ruling controller 2026-12-17: thêm vế "có ít nhất một danh sách" để tránh đúng-huyền-nhận với shape detail không có list top-level; implementer đã làm đúng, sửa wording cho khớp.)
- Còn lại → `VERIFIED`; `sources=[{'title': spec.title, 'type':'database', 'source_scope': spec.key, 'preview': <cắt 200 ký tự>}]`; `details={'scope':'system', 'scope_note': spec.scope_note}`; text JSON `ensure_ascii=False, default=str`, cắt tại `MAX_RESULT_CHARS` kèm "… (đã rút gọn)".
- Backend bắt mọi exception → `UNAVAILABLE`, "Không truy vấn được <title>; không suy đoán dữ liệu." (không lộ chi tiết upstream). Gọi client qua `asyncio.to_thread` + `asyncio.wait_for(..., QA_TOOL_TIMEOUT)`.

Client factory Abnormal: `readonly_abnormal_client(username, password, api_url)` đọc từ env theo `env_required`; **không** dùng default hard-code trong `domain/abnormal/config.py:35-36`.

- [ ] **Step 1: Viết test thất bại** — `tests/test_qa_toolkit.py`:
  - `test_import_without_config_is_safe`: import module khi env trống không raise; `configured(ABNORMAL_SPEC) is False`.
  - `test_catalog_is_allowlisted_and_strict`: đúng 5 tool, tên bắt đầu `abn_`, `guest_allowed is False`, `schema()["function"]["parameters"]["additionalProperties"] is False`; không tên nào chứa `navigate`, `confirm`, `delete`, `write`.
  - `test_map_result_error_branches`: `{"error":"AUTH"}` → UNAVAILABLE; `{"error":"WEIRD"}` → ERROR; `{"total":0,"rows":[]}` → NOT_FOUND; `{"total":1,"rows":[{"x":1}]}` → VERIFIED + `details["scope"]=="system"` + `sources[0]["source_scope"]=="abnormal"`.
  - `test_backend_denies_when_unconfigured`: backend trả UNAVAILABLE không gọi HTTP (monkeypatch factory để raise nếu được gọi).
  - `test_backend_calls_client_with_args`: fake client ghi nhận lời gọi; `run({"form_id":"Q0202-07-0001"})` → client nhận đúng tham số; kết quả VERIFIED.
  - `test_backend_timeout_is_unavailable`: fake client sleep > timeout (monkeypatch `QA_TOOL_TIMEOUT` về 0.05) → UNAVAILABLE.
  - `test_open_in_source_link`: tool `abn_open_in_source` dựng URL bắt đầu bằng `MES_WEB_URL` cấu hình giả và chứa `formid=`.
- [ ] **Step 2: Chạy test xác nhận thất bại** — Run: `scripts/meibook-python -m pytest tests/test_qa_toolkit.py -q`. Expected: FAIL.
- [ ] **Step 3: Hiện thực `src/api/qa_toolkit.py`** theo Interfaces + quy tắc map_result ở trên. Import vendored theo khuôn `work_mms.py:20-31` (chèn `agents/agent-platform/agent` vào `sys.path`, `importlib.import_module(spec.tools_module)`). Lưu ý đã kiểm chứng: chuỗi import của `domain.abnormal.tools` chỉ cần stdlib + `requests` + `agent_core.retrieval` thuần Python — an toàn trong container app; nếu một ngày dep nặng xuất hiện, fallback là stub `sys.modules` các module nặng trước import (ghi chú thích trong file).
- [ ] **Step 4: Chạy test xác nhận pass** — Run: `scripts/meibook-python -m pytest tests/test_qa_toolkit.py -q`. Expected: PASS.
- [ ] **Step 5: Không commit**; báo người dùng.

---

### Task 3: Nối Abnormal vào Work + nhãn phạm vi + từ chối câu hỏi theo-user

**Files:**
- Modify: `src/api/config.py` (thêm cờ `QA_UNIFIED_TOOLS_ENABLED`, mặc định false, theo khuôn `_flag` ở dòng 62)
- Modify: `src/api/main.py` (khối `if config.WORK_AGENT_ENABLED:` ~4536-4555: đăng ký tool + backend Abnormal khi cờ bật và `qa_toolkit.configured(ABNORMAL_SPEC)`)
- Modify: `src/api/work_agent.py` (chuỗi `SYSTEM`: thêm quy tắc phạm vi + từ chối câu hỏi theo-user; không đổi cấu trúc khác)
- Modify: `.env.docker.example` (thêm 3 biến `QA_ABNORMAL_API_URL/USER/PASS` để trống)
- Test: `tests/test_qa_work_wiring.py`

**Interfaces:**
- Consumes: `qa_toolkit.ABNORMAL_TOOLS`, `qa_toolkit.build_backends(ABNORMAL_SPEC)`, `work_agent.register_tools`, `work_agent.configure`.
- Produces: tool `abn_open_in_source` trong catalog Work; các summary `work_tools` mang `scope`/`scope_note`; `config.QA_UNIFIED_TOOLS_ENABLED`.

Hai dòng thêm vào `SYSTEM` (viết theo giọng các dòng hiện có, tiếng Việt):
- "Dữ liệu Abnormal/5M1E/MSM là toàn hệ thống, không phân quyền theo người xem; luôn nêu rõ phạm vi này khi trình bày số liệu."
- "Câu hỏi mang tính cá nhân (báo cáo của tôi, máy tôi phụ trách, việc tôi cần duyệt) không trả lời được bằng dữ liệu toàn hệ thống: nói rõ giới hạn và dùng `abn_open_in_source` hoặc gợi ý mở hệ thống gốc."

- [ ] **Step 1: Viết test thất bại** — `tests/test_qa_work_wiring.py`:
  - `test_abnormal_tools_registered_when_enabled`: bật cờ + env giả → `register_tools(qa_toolkit.ABNORMAL_TOOLS)` vào Work (dùng fixture cách ly theo khuôn `tests/test_work_mms.py:9-33`); `TOOL_BY_NAME` chứa `abn_search_reports`; guest bị từ chối qua `_execute` (status DENIED).
  - `test_backends_registered`: `work_agent._backends` (sau configure giả lập) chứa 5 key `abn_*` + `abn_open_in_source`.
  - `test_system_prompt_pins_scope_rules`: `"toàn hệ thống"` trong `work_agent.SYSTEM` và `"abn_open_in_source"` trong `work_agent.SYSTEM`.
  - `test_wiring_skipped_when_flag_off`: cờ tắt → không tool `abn_*` nào được đăng ký (mô phỏng đúng nhánh `if` trong main bằng cách gọi cùng hàm wiring đã tách ra — xem Step 3).
- [ ] **Step 2: Chạy test xác nhận thất bại** — Run: `scripts/meibook-python -m pytest tests/test_qa_work_wiring.py -q`. Expected: FAIL.
- [ ] **Step 3: Hiện thực wiring** — Tách phần đăng ký QA trong `main.py` thành hàm module-level `_register_qa_tools()` gọi từ khối `WORK_AGENT_ENABLED` (để test gọi trực tiếp không cần dựng app). Thêm 2 dòng SYSTEM. Thêm 3 biến env vào `.env.docker.example`.
- [ ] **Step 4: Chạy test xác nhận pass** — Run: `scripts/meibook-python -m pytest tests/test_qa_work_wiring.py tests/test_work_agent.py tests/test_work_tools.py -q`. Expected: PASS.
- [ ] **Step 5: Suite backend mặc định đầy đủ** — Run: `scripts/meibook-python -m pytest tests/ -q --ignore=tests/test_mes_integration.py --ignore=tests/test_mkac_pipeline.py`. Expected: PASS.
- [ ] **Step 6: Không commit**; báo người dùng kèm danh sách file đã đổi.

## Ngoài phạm vi kế hoạch này (việc tiếp theo, cần duyệt riêng)

1. Tool 5M1E (`f5_*`) — cần chốt cách dán nhãn hai tầng (web API vs catalog) và chặn nhầm 4.800 dòng.
2. Tool MSM (`msm_*`) — **chặn bởi upstream**: cần mở `MSM_READ_API_IDS` (`domain/msm/readonly.py:16-22`, hiện 5 mã / tool đọc dùng 13 mã) và khoá fallback Oracle (`domain/msm/insight/oracle_views.py:73-89` đang fail-open).
3. Chip nhãn phạm vi trên frontend (render từ `work_tools[].scope`) + `npm run build`.
4. Benchmark chéo miền bằng `scripts/benchmark_work_synthetic.py`, chạy lặp.
5. Sửa upstream: confirm giả của Abnormal (`domain/abnormal/service.py:582-603`), mật khẩu mặc định `domain/abnormal/config.py:35-36`.
6. Dời proxy MSM sang đường Work khi luồng ghi được duyệt riêng; khi đó 2 proxy còn lại thành dead code và xóa một đợt.
7. (Review Task 1, Minor #1) Pin bảng caps kỳ vọng per-domain trong `tests/test_domain_proxy.py` (MSM={actions,forms,lookup}, FIVEM1E/ABNORMAL=∅) thay vì branch theo `spec.caps`, để việc thêm caps về domain read-only sau này bị test bắt.
8. (Review Task 1, Minor #2) Khai báo `unavailable_code` tường minh trong `ProxySpec` thay vì derive bằng thay chuỗi `NOT_CONFIGURED`→`UNAVAILABLE` (`src/api/domain_proxy.py:51-54`).
9. (Task 3 concern #1) Bullet `- QA/QMS chưa tích hợp...` trong `work_agent.SYSTEM` mâu thuẫn với tool `abn_*` khi `QA_UNIFIED_TOOLS_ENABLED=true` — làm conditional (khuôn note MMS trong `_stream`) hoặc bỏ khi QA tools đã đăng ký.
10. (Task 3 concern #5 — đã sửa theo final review) **GIỮ NGUYÊN** các env `MSM_AGENT_BASE`, `ABNORMAL_AGENT_BASE`, `FIVEM1E_AGENT_*` (dòng ~219-225) trong `.env.docker.example`: chúng vẫn được tiêu thụ — `domain_proxy.load_config` (`src/api/domain_proxy.py:57-83`) derive `*_AGENT_BASE/USER/PASS/TIMEOUT_S` từ `spec.prefix` (`msm`/`fivem1e`/`abnormal`). Nếu dọn theo wording cũ, cả 3 bề mặt proxy mất config → 503. Chỉ dọn khi thực sự bỏ proxy surface (xem item 6).
11. (Task 3 concern #2, chi tiết hoá mục 3) Frontend: map label hiển thị cho tool `abn_*` trong `workToolLabel` + render `scope_note`/dòng "toàn hệ thống" từ `work_tools[].scope` — payload SSE đã mang sẵn (ghim bởi `test_scope_label_flows_into_work_tools_summary`).
12. (Final review Minor #3) Cân nhắc mở rộng disclosure check cho tool QA: hiện `work_agent.py:327,364-367` chỉ đặt `user_text = json.dumps(args)` cho tool `mms_`; tool `abn_` có `argument_schema` → `user_text=""` → bỏ qua `is_disclosure_request`. Impact thấp (args read-only, SYSTEM đã có rule chống injection trong data) — ghi nhận để cân nhắc, không bắt sửa trong wave này.
13. (Final review Minor #4, note vận hành) Khi bật `QA_UNIFIED_TOOLS_ENABLED`: set `QA_ABNORMAL_API_URL` + `MES_WEB_URL` trong `.env.docker` đúng MES instance thật (tránh default vendored `MES_API_URL=http://192.86.0.226:1123` / `MES_WEB_URL=http://192.86.0.226:1122` cho deep link `abn_open_in_source`); smoke test với cờ on VÀ off để verify cả 2 nhánh wiring.

## Tự kiểm (self-review đã chạy)

- Phủ spec: mọi mục của khung đã duyệt có task sở hữu (proxy→T1, toolkit→T2, wiring+nhãn+từ chối→T3); mục 5M1E/MSM/frontend/benchmark/upstream nằm ngoài phạm vi có chủ đích và đã liệt kê.
- Quét bước: mỗi bước cho phép viết đúng một thứ hợp lý; không có bước "xử lý edge case" mơ hồ.
- Nhất quán kiểu: tên `DomainToolkitSpec`, `map_result`, `ABNORMAL_TOOLS`, `QA_UNIFIED_TOOLS_ENABLED` thống nhất giữa T2/T3 và khối Interfaces.
- Review Focus: cả 5 dạng lỗi đều có test ghim ở task sở hữu (T1: 1-2, T2: 3-4, T3: 5).
- Tỉ lệ: plan ngắn hơn spec mô tả vì phần lớn quyết định đã nằm trong Global Constraints và Interfaces.
