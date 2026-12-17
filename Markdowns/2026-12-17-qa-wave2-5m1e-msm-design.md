# Thiết kế — QA Wave 2: tool đọc 5M1E + MSM trong Work agent

- **Ngày:** 2026-12-17
- **Trạng thái:** chờ người dùng duyệt (trước khi viết plan SDD)
- **Nối tiếp:** phase 1 — commit `53db20a` (nhánh `hungvd/dev`), plan `Markdowns/2026-12-17-qa-unified-read-plan.md`, follow-up #1/#9/#10/#11/#13.

## 1. Intent và why

Phase 1 gộp ba QA agent thành một toolkit đọc duy nhất (`qa_toolkit.py`) nhưng chỉ wiring miền Abnormal (`abn_*`). Người dùng hỏi "danh sách báo cáo 5M1E" ở tab Work và nhận dữ liệu Abnormal vì:

1. Chưa có tool `f5_*`/`msm_*` nào được đăng ký — model không có cách nào truy vấn đúng miền.
2. Rule SYSTEM (follow-up #9) nêu danh cả ba miền "Abnormal/5M1E/MSM là toàn hệ thống..." như thể miền nào cũng khả dụng, thắng rule cũ "QA/QMS chưa tích hợp".

Wave 2: nối 5M1E + MSM vào cùng khuôn toolkit, viết lại rule SYSTEM cho đúng thực tế, để câu hỏi 5M1E/MSM được trả lời từ đúng miền với nhãn phạm vi chính xác.

## 2. Sự kiện đã xác minh (đo thật 2026-12-17, không suy)

| Hạng mục | Kết quả |
|---|---|
| QA-ETL `http://192.168.10.139:8765` | Sống; `/health` ok; đủ 4 view MSM + view 5M1E (200 với key; as_of MSM `2026-12-16`, 5M1E `2026-12-14`, `data_status: OK`) |
| Key QA-ETL | `MSM_VIEW_API_KEY` == `FIVEM1E_CATALOG_API_KEY` (một key cho cả app); key MMS (`:8766`, app khác) **không** dùng thay được (401) |
| MSM KONG `192.84.100.67:9000` | Sống; signin `/user/signin` bằng `MSM_USER/MSM_PASSWORD` → 200 (1 probe, cap 3/600s) |
| 5M1E web API `192.86.0.225:3700` | Sống; signin `view5m1e` → 200; bảng `5m1eRegischanging` = **80 dòng / 30 cột**, `truncated: False` |
| Default vendored (`192.168.10.14:8765` — `domain/msm/config.py:32`, `domain/fivem1e/config.py:42`) | Cũ, không tới được (timeout) → bắt buộc override URL bằng env |
| `oracledb` trong image app | **Không có**; chuỗi import `domain.msm.tools → insight_tools → oracle_views → import oracledb` (module-level) crash lúc đăng ký tool |
| Signin cap `ReadOnlySession` | Đếm **per session instance** (`agent_core/readonly_session.py:37,53-61`) → client mới mỗi lần gọi = mỗi lần signin một, đội tầng KONG |
| Allowlist MSM `MSM_READ_API_IDS` | 5 mã / tool đọc dùng 13 mã → 5 tool dynamic bị gate chặn |
| Credential Meibook | `QA_ABNORMAL_*` (phase 1) trùng khít `MES_*` trong `agent/.env`; `agent/.env` được vendored `agent_core/config.py:27` tự load trong container (`setdefault` — env compose thắng) |
| `.env.docker` | Đã merge (17/12, giá trị không qua chat): `MSM_VIEW_API_URL`, `FIVEM1E_CATALOG_URL` → `192.168.10.139:8765`; `MSM_USER`, `MSM_PASSWORD`, `MSM_VIEW_API_KEY`, `FIVEM1E_CATALOG_API_KEY`, `MES_WEB_URL`, `QA_FIVEM1E_API_URL/USER/PASS`. **Không** merge `MSM_ORACLE_*`/`ORACLE_*`/`EVAL_VIEW_*` (thiết kế API-only) |

Tài liệu hợp đồng QA-ETL: `agents/agent-platform/knowledge/msm/faq/api-reference.md` (untracked — xem §4 mục tài liệu).

## 3. Goals

1. **`FIVEM1E_SPEC` (prefix `f5_*`)** — tool đọc 5M1E hai tầng:
   - Tier A (web API `QA_FIVEM1E_*`): `search_reports`, `get_report_detail`, `count_reports`, `list_reports`... (allowlist chốt ở plan sau khi soát từng tool trong 21 tool có sẵn).
   - Tier B (catalog QA-ETL): `get_division_workload`, `get_stale_reports`, `get_bottleneck_steps` — chỉ expose khi `FIVEM1E_CATALOG_API_KEY` non-blank.
   - Nhãn phạm vi **riêng từng tier** (tier A: "toàn bộ báo cáo mà tài khoản service nhìn thấy — toàn hệ thống"; tier B: "aggregate toàn hệ thống từ mart QA-ETL, kèm as_of").
   - Cap dòng: `page_size=240`, `max_pages=2` (480 dòng ≈ 6× dữ liệu hiện tại 80 dòng); flag `truncated` phải được surface, không im lặng cắt.
2. **`MSM_SPEC` (prefix `msm_*`)** — tool đọc MSM:
   - Dynamic: chỉ tool có **mã chính** nằm trong allowlist 5 mã hiện hành (`get_overview`, `search_machines`, `get_msa_plan`, `get_stuck_items`, `compare_groups`, `find_person`; `get_machine_detail` — builder cân nhắc theo ràng buộc §7.3).
   - Insight 3 tool (`get_executive_report`, `get_urgent_actions`, `get_workload_forecast`): **API-only** qua injection `_fetcher` — không bao giờ chạy nhánh Oracle.
   - `MSM_VIEW_API_URL/KEY` thiếu hoặc QA-ETL chết → UNAVAILABLE (fail-closed), không fallback Oracle.
3. **Stub `oracledb`**: thêm vào `_HEAVY_STUB_TOPS` trong `qa_toolkit.py` (cơ chế langgraph có sẵn; `setdefault`, whitelist chặt, không đè module thật).
4. **Client cache per spec** (thread-safe, một tiến trình một client/token) — khỏi signin mỗi lời gọi; precedents: `AbnormalTokenCache` của proxy cũ.
5. **SYSTEM prompt**: thay 2 dòng rule phạm vi hiện tại bằng rule mô tả đúng miền đã nối sau wave này; dọn bullet mâu thuẫn "QA/QMS chưa tích hợp" (giải follow-up #9).
6. **Từ chối câu hỏi personal + deep link**: mở rộng khuôn `open_in_source` (MSM có `MSM_WEB_URL`; URL web 5M1E chưa rõ → có thể chỉ deflect bằng văn bản, builder chốt).
7. **Env**: `.env.docker.example` bổ sung đủ key mới (giá trị trống); `.env.docker` thực tế đã sẵn (bảng §2).
8. **Test**: theo §8.

## 4. Non-goals

- 5 tool MSM bị gate allowlist chặn (`get_calibration_plan`, `get_alert_recipients`, `get_department_profile`, `get_daily_digest`, nhánh archive của `get_machine_detail`) → **follow-up upstream** (mở `MSM_READ_API_IDS` 5→13 trong repo `mkac-ai/ai-common/msm-agent`, re-import theo VENDOR.md). Wave này không expose tool luôn-fail.
- Nhánh Oracle: không dùng, không merge cred, không cài driver.
- Luồng ghi, proxy surface cũ (`domain_proxy` — `/msm/query/stream`...): không đụng (follow-up #6/#10 giữ nguyên env cũ).
- Frontend: label hiển thị cho `f5_*`/`msm_*` + chip scope (follow-up #11) — giữ deferred như `abn_*`.
- **Không sửa snapshot** `agents/agent-platform/**` (VENDOR.md). File `api-reference.md` người dùng thêm vào `knowledge/msm/faq/`: hiện untracked, không ảnh hưởng tree hash đã commit; nếu muốn commit thì nên dời ra ngoài snapshot (docs/ của upstream bị loại có chủ đích khi import) — người dùng quyết.
- Tool 5M1E phụ thuộc LLM vendored (biết đâu là `summarize_report`, `explain_field`...) — loại khỏi wave (model Meibook đã lo phần tóm tắt; thêm một LLM route nữa là việc vô ích); builder soát và liệt kê chính xác trong plan.

## 5. Constraints

- Snapshot read-only; không edit, không monkey-patch hành vi vendored (trừ injection `_fetcher` — tham số có sẵn của tool, và stub `oracledb` theo khuôn đã duyệt).
- Error discipline phase 1 (Review Focus #4): error dict/exception upstream không bao giờ thành VERIFIED, không rò rỉ chi tiết nội bộ; text cố định theo status.
- Gate 3 lớp không đổi: `CHAT_ENABLED` → `WORK_AGENT_ENABLED` → `QA_UNIFIED_TOOLS_ENABLED=true` + env đủ non-blank (fail-closed).
- Phạm vi system-wide, không chuyển danh tính người dùng xuống upstream; câu hỏi personal → deflect + link hệ thống gốc.
- PII: giữ nguyên allowlist của vendored (loại `history-bi`/`mail-bi`/`people-change-bi`); không expose view PII thô.
- Không in/log giá trị secret; probe signin ≤ 1 lần/làn (respect cap 3/600s).
- Không commit/merge/push, không restart stack 8001 khi chưa được yêu cầu rõ (guardrail AGENTS.md).

## 6. Approaches (đã cân nhắc)

- **A — Mở rộng `qa_toolkit.py` theo khuôn phase 1 (chọn):** thêm `FIVEM1E_SPEC`, `MSM_SPEC` + 3 generalization (injection `_fetcher` cho insight, client cache, `open_in_source` đa miền). Tái sử dụng 100% cơ chế đã review (spec/catalog/map_result/guard); diff tập trung.
- **B — Hồi sinh proxy surface cũ (`domain_proxy`):** bị loại — frontend không còn gọi, hướng thống nhất vào Work đã được duyệt ở phase 1.
- **C — Tự viết tool Meibook-side (không vendored):** bị loại — trùng lặp logic, lệch hợp đồng upstream, mất allowlist read-only sẵn có.

## 7. Quyết định đã chốt (trong hội thoại, 17/12)

1. **Insight MSM API-only qua `_fetcher`** (đề xuất của người dùng): 3 tool insight nhận hook DI sẵn (`insight_tools.py:15,30,52`); inject fetcher đọc QA-ETL, fail-closed khi thiếu key/API chết. Nhánh Oracle không bao giờ chạy; cred Oracle không vào Meibook.
2. **Stub `oracledb`** trong `_HEAVY_STUB_TOPS` thay vì cài driver/rebuild image (precedent langgraph; đường Oracle chết hẳn theo thiết kế).
3. **MSM dynamic chỉ tool có mã chính trong allowlist 5 mã.** Tool hỗn hợp (chính được, nhánh phụ bị gate — vd `get_machine_detail` fallback ARCHIVE): chỉ nhận nếu nhánh phụ fail-closed sạch (UNAVAILABLE, không crash, không dữ liệu gây hiểu lầm); builder quyết, ghi rõ trong plan.
4. **Cap dòng tier A**: `page_size=240`, `max_pages=2`; surface `truncated`.
5. **Client cache per spec** thay vì client-mới-mỗi-lần-gọi (signin cap per-instance; giảm tải KONG/web API; tận dụng cache 60s của 5M1E, TTL 300s của view client).
6. **Đặt tên env**: `QA_FIVEM1E_API_URL/USER/PASS` cho factory (theo precedent `QA_ABNORMAL_*`); MSM dùng tên vendored (`MSM_USER`, `MSM_PASSWORD`, `MSM_VIEW_API_URL/KEY`, `FIVEM1E_CATALOG_URL/API_KEY`) vì vendored config đọc trực tiếp; URL override đã merge vào `.env.docker`.
7. **Tier B chỉ expose khi key có** — không tool luôn-fail trong catalog.
8. **Nêu `as_of_date`/`data_status`** khi trình bày số liệu (docs §7: `data_status != OK` phải nói rõ; as_of 5M1E chậm hơn MSM 2 ngày — thực tế đã đo).

## 8. Còn lại cho builder (chi tiết trong plan SDD)

- Allowlist chính xác từng tool: soát 21 tool 5M1E (LLM-dependency, PII, hành vi thiếu tier) và 6-7 tool MSM dynamic (bảng mã API từng tool).
- Cơ chế injection `_fetcher` trong `_registry_backend` (chỉ áp tool insight MSM; tool khác không bị ảnh hưởng) + test chứng minh không đường nào chạm Oracle.
- Implement + test client cache (không signin lặp; concurrency).
- Cụm từ SYSTEM mới (rule phạm vi theo miền + rule 5M1E tier A/B + giữ rule deflect personal).
- Deep link MSM/5M1E cho `open_in_source` (khảo sát `MSM_WEB_URL`, URL web 5M1E).
- Test pin: catalog count từng spec (drift vendored fail to), guard blank-env factory, wiring on/off per spec, fail-closed (thiếu key, API chết, gate chặn), map_result unchanged, `truncated` flag, SYSTEM prompt.
- `.env.docker.example` + ghi chú vận hành (thay cred mặc định khi có; rotate mật khẩu 5M1E — đã lộ trong chat).
- Verify: suite targeted + full baseline (baseline phase 1: 1138 passed/37 failed/15 errors — mọi failure environmental/data-local); smoke trên stack 8001 **khi người dùng cho phép** (cờ on và off).

## 9. Rủi ro & ghi chú vận hành

- QA-ETL chết/sỉ → insight MSM + tier B 5M1E UNAVAILABLE (chấp nhận, fail-closed; không fallback Oracle theo thiết kế).
- as_of 5M1E `2026-12-14` vs MSM `2026-12-16` — độ tươi lệch nhau, model phải nêu as_of.
- Mật khẩu `view5m1e/123456` đã xuất hiện trong lịch sử chat → khuyến nghị rotate (note vận hành, không blocker).
- Env proxy cũ (`MSM_AGENT_*`, `FIVEM1E_AGENT_*`, `ABNORMAL_AGENT_*`) giữ nguyên (follow-up #10 — `domain_proxy` vẫn tiêu thụ).
- Upstream fix (allowlist 13 mã + lazy `import oracledb` + bỏ hẳn nhánh Oracle trong `fetch_all_views`) là việc riêng của repo `mkac-ai/ai-common/msm-agent`; sau khi sửa + re-import, wave 2 chỉ cần nới allowlist là đủ 5 tool còn lại.
