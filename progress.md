# progress.md — Nhật ký bàn giao giữa các phiên

> Quy tắc: entry mới nhất ở trên cùng; giữ khoảng 10 entry gần nhất (entry cũ hơn
> có thể xóa vì đã nằm trong Git history). Chỉ ghi kết quả của lệnh đã thật sự chạy.
> **Không** ghi secret, token, mã nhân viên, tên người hay số liệu HR/MES thật.
> Trạng thái tính năng nằm ở `feature_list.json`; quy trình phiên nằm ở `CLAUDE.md`
> → "Session Harness".

## Current state

- **Dev ngày 23/12/2026.** Meibook Work trên nhánh `dev` dùng Qwen3-4B-Instruct-2507 NF4 và adapter `router-v2` để gợi ý công cụ cho câu hỏi nhà máy có một mã trong phạm vi công ty. Model trả lời vẫn do Work chọn qua LiteLLM. Cấu hình cục bộ bật profile `factory-router` và `FACTORY_ROUTER_ENABLED=true`. Xem `scripts/factory_qlora/README.md` để chuẩn bị cache và vận hành.
- **Xác minh.** Bốn câu tổng hợp QA/MES/WMS/MMS qua worker mất 518–665 ms mỗi câu. Work với model thật và backend nghiệp vụ giả lập chọn đúng công cụ đầu và giữ đúng mã 4/4. Cổng Dev 8002 trả SSE có gợi ý, 8443 báo ready. Khi worker chưa chạy, Work vẫn trả lời. Kiểm thử mặc định đạt 1.542 bài backend, 165 bài frontend, build Vite và Pyflakes đạt.

- **Dev ngày 22/12/2026.** Workspace `/home/jkl/Code/meiwork`, nhánh `dev`. Meibook chạy từ submodule GitLab `services/meibook` trên nhánh `dev` theo dõi `origin/dev`. Chạy lệnh Meibook từ thư mục con này. Checkout GitHub cũ là bản dự phòng tại mốc chuyển, có lịch sử Git khác.
- **Runtime.** Cả năm container `meibook-dev` dùng thư mục mới. Web `8002` và TLS `8443` hoạt động. LiteLLM `4001` gọi được gateway LAN với model mặc định `vtea-1.2`. Qdrant `6334` có ba collection xanh. Probe QA và kết nối CCTVAI bị timeout. Telemetry CCTVAI thiếu cấu hình URL hoặc đường dẫn token.

## Ghi chú trước khi chuyển sang GitLab

- **Hiển thị câu trả lời Dev (18/12, chưa commit):** mỗi prompt mới tự cuộn theo đáy câu trả lời cho đến khi prompt chạm mép trên (~12 px) thì dừng; sau đó khung nhìn đứng yên, câu trả lời mọc xuống dưới; câu trả lời ngắn hơn một màn hình không cuộn; người dùng tự cuộn giữa chừng thì ngừng bám đuôi đến hết lượt. Tốc độ hiện ~5 s câu thường, ≤8 s bảng lớn. Frontend 159 test, build `index-Dbh-wKKA.js`, harness full PASS.

- **UI Chat/Work/Admin Dev (18/12, chưa commit):** rà soát và sửa P1–P3 giao diện (nút hiện toàn bộ neo đúng, effect phím tắt ổn định, `/admin` có cổng đăng nhập riêng, preview nguồn theo `source_scope`, model id lấy từ `/ui/config`, dọn dead code/CSS mồ côi, a11y Admin/Survey). Frontend 157 test, build Dev mới (`index-oQrxo1xY.js`), harness full PASS. Chi tiết ở entry phiên đầu tiên.

- **QA hợp nhất trên Dev (18/12):** `integrate/qa-hung` @ `eb0f944` đã merge fast-forward vào `dev` và push `origin/dev`; commit `579f075` thêm nhãn trạng thái UI (`abn_*`→QMS, `f5_*`→5M1E, `msm_*`→MSM), docstring và mục `work.qa_unified`. `.env.docker` Dev có block QA (`QA_UNIFIED_TOOLS_ENABLED=true` + 13 key, sao từ env server 17/12, không in giá trị; backup `.env.docker.bak-20261218-093059`, `.env.docker.bak-20261218-101418`) + `MSM_KONG_URL=http://172.19.0.1:19000`. **MSM KONG qua SSH local forward từ máy Dev qua server Production** (`mkacai-prod`): systemd user unit `meibook-msm-tunnel.service` (`~/.config/systemd/user/`, enabled, Restart=always), `ssh -N -L 172.19.0.1:19000:192.84.100.67:9000 mkacai-prod`; chỉ bind gateway mạng Compose `meibook-dev_default` (`172.19.0.1`), không mở ra LAN. Compose Dev thêm `AGENT_DATA_DIR=/app/data/qa_agent/data` và `AGENT_LOG_DIR=/app/data/qa_agent/logs` vì vendored agent platform ghi CSV/spill MSM vào data/log dir (snapshot mount `:ro` → lỗi `Read-only file system`). Cờ bật, đủ 3 miền (Abnormal 6, 5M1E 21, MSM 10 → 37 backend, 44 tool Work). Smoke container sau recreate: **toàn bộ 7 tool MSM dynamic + 3 insight, Abnormal và 5M1E `VERIFIED` scope `system`**; guest `DENIED`. `f5_search_reports` trả 12k ký tự bị cắt do `MAX_RESULT_CHARS`; 5 tool MSM bị allowlist chặn không đăng ký. `/health`, `/ui/config`, `/work/models`, `/admin` 200; harness full PASS (1476 backend, 180 frontend). 5 file Oracle chưa commit vẫn giữ nguyên. Lưu ý: tunnel phụ thuộc `mkacai-prod` SSH key; nếu Production đổi key/không tới được KONG thì các tool MSM dynamic trả `UNAVAILABLE` (insight MSM vẫn chạy qua QA-ETL `192.168.10.139:8765`).

- **Oracle 17/12:** Dev đọc được cặp MES/WMS và mốc MMS. Cron máy AI chờ reader; checkout server khác main. Chưa xác minh lại runtime Production. Không tự thay live.

- **Production deploy `dev` (18/12):** thêm `AGENT_DATA_DIR=/app/data/qa_agent/data`, `AGENT_LOG_DIR=/app/data/qa_agent/logs` vào `docker-compose.web.yml` (commit `f992f67`, push `origin/dev`). Trên `mkacai-prod`: checkout nhánh `dev` từ `origin/dev` @ `f992f67` (thay `hungvd/dev` @ `e45f9a5`; `hungvd/dev` vẫn còn), build `frontend/dist` bằng container `node:20-bookworm-slim` (`index-3jBSS1Mm.js`), recreate `meibook-web`. Preflight khớp: project `vllm-pd`, `docker-compose.web.yml`, port 8001, mount `./src`, `./data`, `./frontend/dist`, `agents/agent-platform/*` đúng. Sau recreate: `/health` healthy, Qdrant OK, `mes_database.available=true`, `mes_wms_database.state=READY`, 154 nhân sự; `/health`, `/ui/config`, `/work/models`, `/admin` 200; `admin/api/me` 404 (Production chưa có `data/admin_owner.json` → admin console tắt). Smoke container: đủ 3 miền QA (37 backend), `abn_lookup_process`, `f5_search_reports`, `f5_get_division_workload`, `msm_get_overview`, `msm_search_machines`, `msm_get_executive_report` → `VERIFIED` scope `system`, guest `DENIED`. Đã dọn `data/qa_agent` smoke trên server; checkout sạch khớp `origin/dev`. Không đổi `main`, không restart LiteLLM/qdrant.

- **Admin Dev 2026-12-17:** trang quản trị `/admin` đã chạy trên Dev (owner theo tài khoản nhân viên chỉ định, gitignored). Ghi metadata-only vào `data/admin_analytics.sqlite`; chưa commit, chưa đụng Production. Xem entry phiên dưới.

- **Work Dev 2026-12-17:** không hiển thị khối tổng kết công cụ cuối câu trả lời; vẫn có nguồn và trạng thái đang xử lý.

- **Đăng nhập Dev 2026-12-17:** chỉ dùng email công ty làm tên đăng nhập cả trước và sau đổi mật khẩu. Mã nhân viên chỉ là mật khẩu ban đầu. Thay thế hướng dẫn đăng nhập bằng ID bên dưới.

- **Chat/Work Dev 2026-12-17:** câu trả lời dài mới hiển thị dần, có nút hiện toàn bộ. Không trì hoãn đọc SSE, không phát lại lịch sử. Đã build Dev.

- **Đăng nhập Dev 2026-12-17:** email công ty + mật khẩu ban đầu cho vào thẳng. `must_change` chỉ dùng nhắc tự nguyện trên avatar; dùng mã nhân viên làm tên đăng nhập sau khi đổi mật khẩu. Bản Dev đã build/restart; không đổi tài khoản thật.

- **Work Dev nâng cấp chọn mẫu:** chọn Lot theo dữ liệu được hỏi, báo cáo tổng trước khi rút gọn, web PCB cố định không chứa mã nội bộ, không tự xếp mức rủi ro. Chưa commit.

- **Pilot mở rộng đã vào Dev (2026-12-16):** Có BOM, phiên bản kế hoạch và danh mục thiết bị; WIP cửa sổ thử rỗng, nhật ký WMS thiếu xác nhận index. Giữ đối chiếu MMS qua Views. Cron chỉ tạo staging, không đổi live. Production không đổi.

- **Work nhà máy Dev (2026-12-16):** Ưu tiên Lot có vật tư và mã máy trùng MMS Views, chỉ là ứng viên. Hai tool riêng cho nhân viên. Lịch server chỉ staging Dev, đang chờ reader; không thay DB, không triển khai main.

- **Oracle MKHC (2026-12-16):** Đã chuyển Dev sang cặp snapshot mới sau kiểm tra staging và backup. Work chọn mẫu nối vật tư MES với WMS cùng batch khi không có audit. MMS vẫn lấy máy độc lập qua Views API. Production đã dùng cặp riêng từ Oracle, kiểm tra sau chuyển đổi đạt.

- **Work chọn mẫu (2026-12-16):** `work_sample.py` chọn Lot MES ưu tiên có tham chiếu WMS và máy MMS riêng theo mốc nguồn. Nếu thiếu WMS hay view công đoạn thì trả kết quả từng phần. Production Compose bật web và khai báo WMS, cần bản xuất gốc đã duyệt, không copy dữ liệu Dev.

- **UI Dev 2026-12-16:** Chỉ còn Chat và Work hợp nhất, không còn giao diện dự phòng Work cũ. Cần `CHAT_ENABLED` và `EMPLOYEE_PASSWORD_AUTH_ENABLED`; `WORK_AGENT_ENABLED` cho Work/khách. Cấu hình công khai qua `/ui/config`. Bản frontend mới đã build; backend Dev đã restart. Các API nghiệp vụ cũ còn nguyên. Chưa commit, chưa đụng Production.

- **Liên kết Work (2026-12-16):** không dùng mã sản phẩm MES để tra vật tư. Một Lot MES → `production_lot_id` → `trans_id` → mã vật tư trên header WMS → tồn theo công đoạn. `lookup_work_links` thêm `material_id` + tháng MMS. Chỉ đối chiếu tạm, không suy tồn riêng Lot hoặc giao dịch đã hoàn thành.

- **Email/mật khẩu nhân viên — đã bật trên Dev, chưa commit:** đăng nhập email công ty + mật khẩu; lần đầu dùng mã nhân viên rồi bắt buộc đặt mật khẩu mới (≥12 ký tự). Truy cập: `http://localhost:8002` hoặc **`https://192.168.10.20:8443`** (proxy TLS `meibook-tls-dev`, chứng chỉ tự ký trong `data/tls/`, trình duyệt sẽ cảnh báo một lần). Mật khẩu/mã khôi phục bị từ chối nếu Origin không nằm trong `EMPLOYEE_AUTH_ORIGIN`; HTTP qua IP LAN không dùng được (UI hiện liên kết HTTPS). Phiên SQLite (`data/employee_auth.sqlite`), cookie HttpOnly; `verify_mkac_employee` từ chối ID không khớp phiên khi `EMPLOYEE_AUTH_ENFORCED=true`; `/auth/employee` chỉ nhận khách. **Quên mật khẩu:** `/auth/password/reset/{request,confirm}` gửi mã 6 số (HMAC, 10 phút, một lần, 5 lần thử) qua `GmailSender` sẵn có của Meibook (tài khoản Gmail/token Dev; NemoClaw cũng gọi Gmail theo đường này qua `lab-ssh`, không có dịch vụ gửi thư riêng); chỉ gửi tới địa chỉ `@meiko.vn` trong danh bạ; đổi mật khẩu + thu hồi mọi phiên cùng một giao dịch; chỉ từ origin HTTPS. **Chưa làm/rủi ro:** chưa gửi thư thật để thử (cần người dùng đồng ý); email suy ra từ tên chưa được xác minh từng hòm thư; rate limit trong bộ nhớ; chứng chỉ tự ký.
- **Danh bạ:** đã bổ sung 5 nhân sự AI/AGV bằng `scripts/upsert_employee_directory.py` (dry-run mặc định, backup `.bak-*`, không drop bảng); tổng 159. Dữ liệu đầu vào chỉ ở `/tmp`, không nằm trong repo.

- **Google login Dev — đang triển khai, chưa sẵn sàng sử dụng:** đã thêm router, UI và kiểm thử offline; chưa xác minh Google thật và còn cần xử lý lifecycle phiên/logout, nhiều tab và GIS trên hai giao diện. Không coi cookie là lớp bảo vệ các API Work/Chat hiện tại. Bản build/runtime đang chạy chưa chứa các chỉnh sửa cuối; chưa triển khai lại sau sửa nonce.

_Cập nhật: 2026-12-10 (đã commit/push QA Survey + MMS preview lên `dev`/`main`, triển khai Production `3b9d62c`, và chuyển LLM chính cả Dev lẫn Production sang `vtea-1.2`)_

- **Checkout:** `/home/jkl/Code/VLLM-PD`, nhánh `dev` @ `f4e7acf` (khớp `origin/dev`; `main` @ `3b9d62c` khớp `origin/main` và Production).
- **Working tree Dev (chưa commit, giữ nội bộ):** `progress.md`, `Markdowns/Compare_UI.md`, `eval/`, `scripts/run_local_modes_benchmark.py`, `tests/test_local_modes_benchmark.py`, và script mới `scripts/switch-llm-upstream.sh`.
- **LLM runtime đã xác minh (2026-12-10):** cả Dev (`:4001`) và Production (`:4002`) đã chuyển `REMOTE_LLM_MODEL=vtea-1.2` trên API LAN mới qua LiteLLM (tắt fallback cho request thử, nhận HTTP 200 `"OK"` từ đúng upstream mới). Azure `gpt-5.4-mini` vẫn giữ làm fallback.

- **Giao diện Dev:** Chat dùng chung nền sáng/tối, cụm nút đổi sáng/tối + Chat/Work cố định góc trên phải ở cả hai chế độ (desktop lẫn mobile), cùng RoamingRobot, 3D NeuralCore dock, thẻ gợi ý tilt 3D, LivePresencePill và MotionToggle với Work. Đã build, chưa commit.

- **Theme Dev:** mặc định Tối. Chat, Work và khảo sát QA chỉ cho chọn Sáng/Tối, không theo giao diện hệ điều hành.

- **Work β (Dev):** giao diện Work duy nhất khi bật, API cũ còn nguyên. Web tự động qua từ khóa do model chọn (không coi là bộ lọc thông tin nhạy cảm). Research là ưu tiên. Dùng upload Chat + ID, truyền text/ảnh. 6 bước, 12k ký tự/tool, 36k tổng bằng chứng, 3200 token trả lời. `lookup_work_links` đối chiếu mã tạm, không chứng minh quan hệ. Xem `config/work_links.json`.

- **Agent platform snapshot:** `agents/agent-platform/` chứa bản sao nguyên vẹn `agent/` và `knowledge/` từ upstream commit `790bffd60f35856533204bf41e5e4dd95a8f1441`; không chứa runtime hoặc Git lồng. Xem `VENDOR.md` về trạng thái test, nguồn và cập nhật.
- **MMS Work tools (Dev):** đã bật và xác thực Views API từ app Dev. Cả 11 tool chỉ đọc cho guest/nhân viên trả được mốc dữ liệu (2026-12-08). Không thay đổi quyền HR/MES/WMS.
- **Kiểm chứng MMS:** guest qua Work gọi tra máy giả thành công hai lần sau một lỗi SSE chưa rõ nguyên nhân. Benchmark chéo mô phỏng chưa ổn định.

## Session log

### 2026-12-25 — Thử SPC với server và model thật, sửa 4 lỗi

- **Đã sửa:** line không tồn tại/chưa hỗ trợ trả `NOT_FOUND` thay vì `VERIFIED`; bỏ sai số float 32-bit của `SPC_X_Chart`; `spc_get_trend` tự trả số điểm, min, max vì model đếm sai; build lại giao diện Dev để có nhãn "SPC".
- **Đã kiểm tra:** `scripts/harness-check.sh full` đạt (1847 backend, 165 frontend); quét 229 line đã liên kết trên server thật, giới hạn của hai tool khớp nhau ở cả 229 line; hỏi model thật bằng tiếng Việt và tiếng Nhật.
- **Trạng thái Dev:** stack chạy từ nhánh `feature/spc-work-tools`; `QA_SPC_API_URL` nằm trong override tạm `/tmp/meibook-spc-override.yml`, chưa có trong `.env.docker`. Recreate app mà thiếu file này thì tool SPC không đăng ký.
- **Chưa làm:** đối chiếu với web SPC; index tài liệu SPC vào Qdrant. Các điểm chờ người quản trị SPC ở entry 23/12 vẫn còn.

### 2026-12-24 — Đưa tài liệu hướng dẫn SPC vào kho MKAC (chưa commit)

- **Đã làm:** thêm mục 19 vào `config/mkac_manifest.json` (internal); prompt và mô tả `company_docs` hướng câu hỏi cách dùng web SPC vào tài liệu; `tests/test_spc_manual.py`. File nguồn `documents/MKAC/19. ...pdf` và `documents/MKAC-md/19. ...md` nằm ngoài Git, phải chép sang máy chạy trước khi index.
- **Đã kiểm tra:** 101 test liên quan passed; dry-run index; parser ra 98 đoạn/98 trang/98 ảnh.
- **Chưa kiểm tra:** index vào Qdrant, chất lượng tìm kiếm tiếng Việt/Nhật, câu trả lời với model thật.

### 2026-12-23 — Tool đọc SPC (`spc_*`) cho Meibook Work (nhánh `feature/spc-work-tools`, chưa commit)

- **Đã làm:** client và chốt chỉ GET trong `src/integrations/spc/`, 6 tool đọc, đăng ký `SPC_SPEC` khi có `QA_SPC_API_URL`, quy tắc prompt, nhãn UI "SPC". Tài liệu: `Markdowns/SPC_API.md`, `Markdowns/SPC_CAU_HOI.md`, spec/plan `docs/superpowers/`.
- **Đã kiểm tra** (venv `~/.venvs/meibook-spc`, Python 3.12, checkout ngoài đường dẫn Dev nên không dùng `scripts/meibook-python`): suite backend 1822 passed, 1 failed (`tests/test_employee_directory.py` alias tên ngắn, cũng fail trên `dev` 52d2467 chưa sửa); frontend 165 passed; `git diff --check` sạch.
- **Chưa kiểm tra:** model thật + server SPC, đối chiếu với web SPC, `npm run build`, `scripts/harness-check.sh full`.
- **Cần người quản trị SPC xác nhận:** vị trí `CheckList` ứng với quy tắc 1–8; giá trị khi máy bị khoá; vì sao `SPC_Main` trả chỉ số 0 trong khi file Excel `SPC_DataStatisticsCpk` có giá trị; `SPC_Main` dường như bỏ qua tham số tháng.

### 2026-12-22 — Chuyển Dev sang submodule Meiwork

- Đối chiếu cấu hình Compose, dừng các service Dev, sao chép nguội bảy thư mục runtime và kiểm tra nội dung, quyền, chủ sở hữu. Khởi tạo lại container với các image Dev hiện có và kiểm tra từng bind mount. Xác nhận ba collection giữ nguyên số điểm.
- Cập nhật đường dẫn Python, các hook, DBHub, script và tài liệu. Build giao diện từ lockfile. Sửa đường dẫn MCP để Calendar có thể khởi động độc lập với Coding Agent.
- Lần chạy đầu trên checkout trống thiếu SQLite danh bạ. Sau khi chuyển dữ liệu, `scripts/harness-check.sh full` đạt 1.476 test backend và 159 test frontend, Pyflakes và Compose hợp lệ. Dữ liệu tài khoản, xác thực, khảo sát và upload của test dùng thư mục tạm.
- Kiểm tra HTTP/HTTPS, tài nguyên Vite, MES/WMS, Calendar discovery và một lời gọi LiteLLM tắt fallback cho request thử. Meiwork đạt 5 nhóm `pnpm meiwork:verify`. `pnpm check` còn 7 nhóm lỗi đã thấy trước khi thêm submodule.

### 2026-12-19 — Hoàn thiện việc nhỏ: script backup vào repo, tài liệu nhánh, dọn nhánh/VS Code

- Đưa script backup Production vào repo: `scripts/meibook-backup.sh` (bản giống hệt bản đang chạy trên `mkacai-prod`, gồm fallback container cho SQLite và `data/` root-only); chú thích cài đặt + cron trong `AGENTS.md` (mục How to Run) và `Markdowns/DEPLOY.md` (mục 14).
- Sửa `CONTEXT.md` cho khớp topology hiện tại: Dev checkout `/home/jkl/Code/VLLM-PD`, Production checkout `/home/mkacai/Code/VLLM-PD`, `main` là nhánh chính/phát hành, port Production `8001/4002/6333`.
- Xoá nhánh local `integrate/qa-hung` (đã merge vào `main`). Giữ nhánh remote `hungvd/dev` và `feat/msm-parity` (của người khác, đã merge) chờ xác nhận.
- Server `mkacai-prod`: xoá 5 bản VS Code server cũ không chạy (giữ `Stable-b0a88…` đang dùng) — giải phóng ~3.2 GB, còn ~70 GB trống (`/` 92%).

### 2026-12-19 — Chuẩn hoá `main` làm nhánh chính, vệ sinh worktree, sửa backup Production, dọn đĩa

- **Commit công việc UI đang dở (local):** commit 36 file frontend + `feature_list.json` + `progress.md` trên `dev` (`9117e70`), commit tài liệu sơ đồ `Markdowns/diagrams/qa-field-map.{html,png}` (`8724d22`). `npm --prefix frontend test` 159/159 đạt trước commit. Không sửa nội dung code.
- **Worktree:** sao lưu patch + file untracked của 4 worktree `.claude/worktrees/agent-*` ra `/home/jkl/Code/meibook-worktree-backup-2026-12-19/` rồi xoá cùng 4 nhánh `worktree-agent-*` (đều đã merge vào `dev`).
- **`main` là nhánh chính:** `origin/main` là ancestor của `dev`; local `main` không có commit riêng nên đưa `main` lên `dev` (`git branch -f main dev`) và push cả `dev` và `main` lên GitHub `origin` (đều `8724d22`). Local checkout chuyển sang `main`. Cập nhật quy ước nhánh trong `AGENTS.md`/`CLAUDE.md`.
- **Production (server `mkacai-prod`, `/home/mkacai/Code/VLLM-PD`):** checkout sang `main`, fast-forward lên `8724d22`; `frontend/dist` cũ sao lưu ở `~/backup-prod-20261219-frontend-dist`; build lại `frontend/dist` bằng container `node:20-bookworm-slim` (`npm test` 159/159, `index-Dbh-wKKA.js`); preflight khớp project `vllm-pd` / `docker-compose.web.yml`; `up -d --no-deps --force-recreate app` chỉ recreate `meibook-web`. Sau recreate: healthy, `/health` 200 (154 nhân sự, MES 7902 lot, WMS READY), `/ui/config`, `/work/models`, `/admin` 200, bundle phục vụ `index-Dbh-wKKA.js`. Không đụng LiteLLM/Qdrant.
- **Backup Production (lỗi 3 đêm 17–19/12):** nguyên nhân — container chạy uid 0 tạo `data/accounts.sqlite`, `data/employee_auth.sqlite`, `data/employee_reset.key` và nhánh `backup-oracle-*/release-*` thuộc root:root 600/700 nên cron user `mkacai` không đọc được. Sửa `~/Code/meibook-backup.sh` (bản cũ `meibook-backup.sh.bak-20261219`): SQLite không đọc được thì chạy backup API trong container `meibook-web` (`docker exec -i`) rồi `docker cp` ra; rsync loại các gốc không đọc được (trừ `*.sqlite*`) và copy chúng qua container (`tar`/`docker cp`), giữ cây `data/...`. Chạy lại: OK 2026-12-19_1151, 1125 file, 9/9 checksum OK, không còn `-wal`/`-shm` trong backup. Kiểm `LAST_STATUS`, `latest`.
- **Dọn đĩa server (từ 7.8 GB → 67 GB trống, `/` 100% → 93%):** prune build cache, xoá 5 container dừng/không dùng (`session-window-debug…`, `strata-dsv41`, `hf-dl-nemotron`, 2 container `vllm-*` đã tắt), xoá image không tham chiếu (`vllm-openai` 35 GB, `cuda 13.5.0-devel` 14 GB, `meibook-web-test:local` 12 GB, `litellm:main-stable`, `terminal-bench`, tag trùng), xoá `/home/mkacai/meibook-export` (4.5 GB, tàn dư migration 01/12, image trùng). Không đụng image/volume đang dùng, stack `ai-hub-*`/`9router`, hay basalt đang chạy model.
- **Dọn đĩa máy Dev (từ 4.9 GB → 41 GB trống):** `docker builder prune -af` (41 GB cache → 0), xoá image cũ không container dùng (`voicevox`, `litellm/litellm`, `postgres:16`, `qdrant:latest`).

### 2026-12-18 — Rà soát và sửa UI Chat/Work/Admin (chưa commit)

- Rà soát read-only toàn bộ `frontend/src` (55 file) rồi sửa các lỗi P1–P3 đã nêu; không đụng backend, không đổi API/SSE, không commit.
- CSS: `.chat-ai-body { position: relative }` để nút "Hiện toàn bộ" bám cuối câu trả lời (trước đó rơi về `.chat-stage`); bỏ magic number `padding-right:224px`/`margin-right:190px`, đưa dock Chat/Work về flow header (`margin-left:auto`) để không đè health pill; xoá CSS mồ côi `.waiting-*`, `.agent-presence-label/copy`, `.chat-foot.is-disclosure`, selector `.message-*` cũ.
- `ChatWorkspace`: effect bàn phím dùng `keyHandlerRef` + deps `[active, ownerId]` (không còn subscribe lại mỗi token); bỏ patch dữ liệu chết (`workTools`, `unverified`, `workScope`, `researchTopic`); model Work/Chat lấy duy nhất từ catalog `/ui/config` (bỏ fallback `vtea-1.2`/`hingon` và allowlist client); `buildWorkPayload` chỉ gửi `model_id` khi có; nhãn "Chia sẻ lịch sử Work" → "Sao chép lịch sử Work (JSON)"; file Work xuất nhãn Bạn/あなた theo ngôn ngữ; đồng bộ `workNote` VI/JA; xoá key copy không dùng.
- `main.jsx` + `source-preview.js`: `/admin` khi chưa đăng nhập hoặc còn mật khẩu ban đầu hiện màn đăng nhập/quyền riêng thay vì rơi vào Chat (và vẫn mở được hộp thoại đổi mật khẩu); preview nguồn gửi đúng `source_scope`/`session_id` từ source; `getJson` giữ `status` để phân biệt lỗi 5xx với mất mạng.
- `PasswordLogin`: câu gợi ý mật khẩu ban đầu chỉ hiện sau lỗi đăng nhập; thông báo `failed` JA khớp VI.
- `Admin`: format lại bằng Prettier (không đổi hành vi); Escape + trap focus cho dialog chi tiết; `aria-label`/`title` cho nút icon, select lọc, nhãn ngày; hàng bảng chọn được bằng bàn phím; icon theme theo `theme`; tạm dừng poll 3s/60s khi tab ẩn; `dateAt` theo múi giờ VN qua `Intl`.
- `QaSurveyApp`: trap focus modal hướng dẫn; báo lỗi khi xuất CSV/MD/JSON hoặc lưu ghi chú thất bại (không im lặng).
- Dọn dead code: xoá `google-login.js`, `account-registration.js` và 2 test tương ứng; bỏ các export chỉ test dùng (`spotlightVars`, `taskTransitionName`, `runViewTransition`, `appendStatusStep`, `formatResponseTime`, `typingEnergyLevel`, `resolveAgentPresence`, `resolveStreamingModePresence`, `waitingCopy`, `formatElapsed`, `introForced`, `fetchPasswordConfig`); cập nhật test tương ứng. `index.html` title → "Meibook".
- Kiểm chứng: `npm --prefix frontend test` 157 test đạt; `npm run build` thành công và Dev đang phục vụ bundle mới (`index-oQrxo1xY.js`); `scripts/harness-check.sh full` PASS (1476 backend, 157 frontend, pyflakes, Compose Dev `config -q`). Chromium mock: `/admin` chưa đăng nhập hiện màn đăng nhập riêng; nút "Hiện toàn bộ" nằm trong `.chat-ai-body` (`position: relative`). Chưa thử tài khoản thật, chưa commit/push, chưa đụng Production.

### 2026-12-18 — Cuộn theo prompt lên mép trên rồi dừng (không bám đuôi cả lượt)

- Thay hành vi "đứng yên hoàn toàn" bằng quy tắc người dùng chốt: mỗi prompt mới neo lại một lần; tự cuộn theo đáy câu trả lời cho đến khi prompt vừa chạm mép trên khung nhìn (margin 12 px) thì dừng hẳn; câu trả lời ngắn hơn một màn hình không cuộn; nếu người dùng tự cuộn giữa chừng thì tắt bám đuôi đến hết lượt.
- `scroll-follow.js`: thêm `anchorFollowTop` (tính `scrollTop` kế tiếp = min(đáy, vị trí prompt − margin)) + 4 test; `ChatWorkspace`: `followStream`/`beginFollow`/`onAnswerGrowth` gọi từ `AnswerReveal.onGrow` và effect token (cho chế độ tắt motion); `handleScroll` phân biệt cuộn do code (`programmaticTopRef`) với cuộn tay của người dùng; bỏ reset bám đuôi trong `finally` của `run()` vì nó tắt trước khi reveal bắt đầu.
- Kiểm chứng: frontend 159 test đạt; build Dev `index-Dbh-wKKA.js`; `harness-check.sh full` PASS. Chromium mock: lượt 2 có prompt bắt đầu cách đỉnh ~483 px, tự cuộn lên còn 274 → 45 → 12 px rồi đứng yên khi câu trả lời tiếp tục dài 672 → 2851 px; cuộn chuột ngược giữa chừng (scrollTop 3877) thì sau đó không tự trôi nữa. Chưa commit.

### 2026-12-18 — Hiển thị câu trả lời không tự cuộn, tốc độ chậm hơn

- `ChatWorkspace`: bỏ auto-scroll khi stream (`followAnswer`/`stickRef`); mỗi lượt mới chỉ neo câu hỏi một lần gần đỉnh khung nhìn (`anchorNewTurn`), sau đó câu trả lời dài ra mà không cuộn; mở thread/fresh load cuộn tới cuối đúng một lần. Nút "cuộn xuống cuối" xuất hiện khi khung nhìn đã trôi khỏi đáy, do `AnswerReveal.onGrow` báo tăng chiều cao (không cuộn).
- `answer-reveal.js`: giảm tốc còn ~5 s cho câu trả lời thường, tối đa ~8 s cho bảng rất lớn (`speed ≈ target/5`, clamp 200–1800 px/s) thay vì ~1,4 s trước đây. Test đệm mới cho tốc độ "đọc được" và giữ test burst lớn.
- Kiểm chứng: frontend 158 test đạt, build Dev mới (`index-Cdjjtu-5.js`); `harness-check.sh full` PASS. Chromium mock: `scrollTop` đứng yên (0) suốt lúc câu trả lời ~1000 px hiện dần trong ~5 s; lượt thứ hai neo câu hỏi cách đỉnh khung nhìn ~483 px và không trôi thêm. Chưa commit.

### 2026-12-18 — Deploy `dev` lên server Production (`mkacai-prod`)

- Local: thêm `AGENT_DATA_DIR`/`AGENT_LOG_DIR` vào `docker-compose.web.yml` (Production cũng bật `QA_UNIFIED_TOOLS_ENABLED`, snapshot mount `:ro`), commit `f992f67`, push `origin/dev`.
- Server `mkacai-prod` (`/home/mkacai/Code/VLLM-PD`): trước đó nhánh `hungvd/dev` @ `e45f9a5` (checkout sạch), `origin/dev` fast-forward được. Fetch + `git checkout --track origin/dev` → `dev` @ `f992f67`.
- Build frontend bằng `docker run --rm --user 1000:1000 node:20-bookworm-slim` (host không có node): `npm test` + `npm run build` → `frontend/dist/assets/index-3jBSS1Mm.js`.
- Recreate `meibook-web` (`docker compose -f docker-compose.web.yml up -d --no-deps --force-recreate app`), chờ `/health` 200 healthy.
- Smoke container: `QA_UNIFIED_TOOLS_ENABLED=true`, 37 QA backend, `abn_lookup_process`, `f5_search_reports`, `f5_get_division_workload`, `msm_get_overview`, `msm_search_machines`, `msm_get_executive_report` → `VERIFIED` scope `system`; guest `DENIED`. Đã dọn CSV smoke `data/qa_agent`.
- Ghi chú: Production không có `MSM_KONG_URL` nhưng tới trực tiếp KONG `192.84.100.67:9000`; không có `admin_owner.json` nên admin console chưa bật (404); `/admin` vẫn trả 200 vì route SPA chung. Không đụng `main`, LiteLLM, Qdrant.

### 2026-12-18 — Đưa QA hợp nhất của Hùng vào Dev

- Merge fast-forward `integrate/qa-hung` (`eb0f944`) vào `dev`, push `origin/dev` (`b1a5a5d..eb0f944`); 5 file Oracle chưa commit giữ nguyên trong working tree.
- `.env.docker` Dev: thêm block QA (14 key, `QA_UNIFIED_TOOLS_ENABLED=true`) sao từ `.env.docker` server Production qua SSH, không in giá trị; backup `.env.docker.bak-20261218-093059`.
- Recreate `meibook-web-dev` (`docker compose -f docker-compose.dev.yml up -d --no-deps --force-recreate app`); build lại `frontend/dist` (`index-3jBSS1Mm.js`, 180 test frontend).
- Sửa nhỏ: `workToolLabel` thêm `abn_*`→QMS, `f5_*`→5M1E, `msm_*`→MSM + test; docstring `work_agent.py` mô tả đúng QA tools; thêm mục `work.qa_unified` vào `feature_list.json`.
- Smoke trong container: 37 QA backend / 44 tool Work; `abn_lookup_process`, `abn_open_in_source`, `f5_search_reports`, `f5_lookup_department`, `f5_get_division_workload`, `f5_get_stale_reports`, `f5_get_bottleneck_steps`, `f5_get_volume_trend`, `msm_get_executive_report`, `msm_get_urgent_actions`, `msm_get_workload_forecast` → `VERIFIED` scope `system`; guest `DENIED`. Còn lỗi môi trường: MSM KONG `192.84.100.67:9000` `No route to host` từ máy Dev (server Production mở) nên tool MSM tra máy trả `UNAVAILABLE`; `f5_search_reports` bị cắt ở 12k ký tự. `/health`, `/ui/config`, `/work/models`, `/admin` 200.
- `scripts/harness-check.sh full` PASS: 1476 backend test, 180 frontend, pyflakes sạch, Compose Dev `config -q` OK.
- Tunnel MSM KONG (cùng ngày): máy Dev không có route tới `192.84.100.67:9000` (server Production tới được). Tạo systemd user service `meibook-msm-tunnel.service` chạy `ssh -N -L 172.19.0.1:19000:192.84.100.67:9000 mkacai-prod` (bind gateway mạng Compose Dev, enabled, tự restart). `.env.docker` Dev đặt `MSM_KONG_URL=http://172.19.0.1:19000` (backup `.env.docker.bak-20261218-101418`). Recreate app lần 2. Tool MSM dynamic lộ lỗi `Read-only file system: /app/agents/agent-platform/agent/data` (vendored ghi CSV/spill vào DATA_DIR; snapshot mount `:ro`). Thêm `AGENT_DATA_DIR=/app/data/qa_agent/data`, `AGENT_LOG_DIR=/app/data/qa_agent/logs` vào `docker-compose.dev.yml` (agent_core.paths_for tự namespace theo domain); recreate lần 3. Smoke: cả 7 tool MSM dynamic (`get_overview`, `search_machines`, `get_machine_detail`, `get_msa_plan`, `find_person`, `get_stuck_items`, `compare_groups`) và 3 insight đều `VERIFIED` scope `system`; Abnormal/5M1E vẫn `VERIFIED`; guest `DENIED`. Data runtime ở `data/qa_agent/` (gitignored, do container tạo — dọn qua container nếu cần). `harness-check.sh full` PASS lần 2.

### 2026-12-17 — Chặn nhận nhầm staging Oracle cũ

- `--pull-latest-dev`: kiểm tra ngày giờ VN, độ lệch manifest, xác minh lại batch đã có. Hai test mới đỏ trước sửa; 50 test liên quan đạt sau sửa. Đã xác minh staging Dev và từ chối báo cáo cũ qua SSH. Chưa có batch mới để thử tải thật. Không thay DB hoặc dịch vụ.

### 2026-12-17 — Trang quản trị Admin (P0–P2) trên Dev

- Thêm `src/api/admin_usage.py` (ghi metadata request/LLM/tool vào `data/admin_analytics.sqlite`, 0600, giữ 90 ngày) và `src/api/admin_console.py` (API `/admin/api/*`: tổng quan, người dùng, request, trực tiếp, phiên, model, tool, báo cáo ngày, sức khỏe hệ thống, chính sách/hạn mức owner-only, CSV export). Không lưu nội dung hội thoại, prompt hay token phiên.
- `src/api/main.py`: gắn router, task housekeeping, chặn phiên bị khóa, route SPA `/admin`. `employee_password_auth.py`: callback `blocked` khi tài khoản bị khóa. `chat_stream.py`/`work_agent.py`: bọc `tracked()`/`llm()`/`tool()`.
- Frontend: `frontend/src/admin/Admin.jsx` + `admin.css`, menu AccountMenu hiện "Trang quản trị" khi có quyền; lazy-load tại `/admin`. Đã build Dev.
- Owner: `data/admin_owner.json` (gitignored, 0600) trỏ tới tài khoản nhân viên được chỉ định; không ghi mật khẩu vào bất kỳ file nào.
- Kiểm chứng: `tests/test_admin_console.py` 8 test đạt (quyền, CSRF, thu hồi phiên, quota, SSE không rò nội dung, snapshot, MMS lỗi, phiên không lộ token); bộ liên quan 159 test đạt; `scripts/harness-check.sh full` PASS; frontend 179 test + build đạt; Chromium headless 1440/390px qua harness cục bộ với danh bạ giả: đủ 10 tab, không lỗi console, không tràn ngang. Smoke Dev sau restart: `/health` OK, `/admin` 200, `/admin/api/*` 401 khi ẩn danh.
- Chưa commit, chưa đụng Production. vLLM panel trống vì chưa đặt `ADMIN_VLLM_METRICS_URL`. Cron nightly vẫn chờ tài khoản reader riêng.

### 2026-12-17 — Bỏ khối trạng thái cuối câu trả lời Work

- Bỏ ToolSteps và cảnh báo tổng hợp khỏi giao diện, không sửa SSE/backend. Frontend 179 test đạt, build Dev thành công. Chromium 1440/390px với SSE giả lập VERIFIED, PARTIAL, NOT_FOUND và unverified: vẫn có nội dung và nguồn, không còn khối trạng thái kể cả sau F5.

### 2026-12-17 — Chỉ nhận email công ty ở ô tài khoản

- Form VI/JA đăng nhập và quên mật khẩu dùng email. API login từ chối ID kể cả sau đổi mật khẩu. Giữ tương thích API khôi phục, khách và lời nhắc mật khẩu tự nguyện.
- 19 test backend liên quan, 179 frontend và harness quick đạt. Đã build và restart app Dev. Chromium 390px kiểm tra nhãn VI/JA và chặn ID/email ngoài miền trước POST. Không thử tài khoản thật.

### 2026-12-17 — Work hiểu thời gian tương đối

- Nguyên nhân: prompt Work không có ngày hiện tại nên model hỏi lại "tháng nào" và ví dụ theo 2025. Thêm `src/api/work_time.py` (Asia/Ho_Chi_Minh): ngày, thứ, hôm nay/hôm qua/tuần này/tuần trước/tháng này/tháng trước/7 ngày qua do server tính, đưa vào system prompt VI/JA. `work_mms._within_anchor` cắt `to_date` về mốc dữ liệu MMS; khoảng nằm hoàn toàn sau mốc thì trả PARTIAL, không coi là không phát sinh.
- Test: `tests/test_work_time.py` (ranh giới năm, tháng nhuận), prompt trong `test_work_agent.py`, cắt khoảng trong `test_work_mms.py`. Chạy lại hội thoại "Trong tháng này" trên Dev với model thật: gọi MMS ngay với 2026-12-01→2026-12-11, nêu mốc 11/12, chỉ hỏi thêm một câu mở rộng. Chưa test trình duyệt. Chưa commit, Production không đổi. Các file đăng nhập đang sửa trong working tree thuộc phiên khác, không đụng.

### 2026-12-17 — Hiển thị dần phản hồi dài

- Tách hiệu ứng sang AnswerReveal ở frontend, bỏ chia nhỏ và sleep trong query-stream. Giữ nguyên Markdown, lịch sử, copy/export. Robot né bảng, không kéo xuống khi người dùng cuộn lên.
- Chromium trên Dev với phiên và SSE mô phỏng: Chat 1440px, Work 390px, giảm chuyển động 768px. Đã thử câu ngắn, bảng 80 dòng, cuộn lên, bỏ qua hiệu ứng, F5. Không gọi model hoặc dùng tài khoản thật.

### 2026-12-17 — Thay đổi mật khẩu tự nguyện

- Login/session trả `employee.initial_password`. Ngăn dùng cùng mã ở cả hai ô, không cho dùng `/activate` để đổi mật khẩu tài khoản đã cấp. Đổi mật khẩu giữ phiên hiện tại, xóa nhắc; cảnh báo trên avatar Chat/Work mở dialog, hủy không chặn sử dụng. Mã ban đầu dễ đoán cho đến khi được đổi.
- Harness full đạt (1356 backend, 175 frontend), build và restart app Dev; Chromium 1440/390 với phản hồi đăng nhập/đổi mật khẩu mô phỏng kiểm tra đăng nhập thẳng, vị trí, F5, hủy, đổi và ẩn nhắc. Không gửi mail, không sửa dữ liệu nhân sự, không triển khai Production.

### 2026-12-16 — Nâng cấp chọn mẫu và tổng hợp Work Dev

- Bổ sung test cho xếp hạng theo dữ liệu, tổng trước rút gọn và mã BOM–MES–WMS, web PCB và nguồn. Full harness 1355 backend, 176 frontend. Restart riêng app Dev, health đạt.
- Chạy lại ba câu với dữ liệu ẩn danh trước model: thời gian 10.2/4.6/14.7 giây; câu 1 nêu đủ 6/6 máy và 4/4 vật tư; câu 2 có BOM, 10/10 mã vật tư, 8/8 mã ba nguồn; câu 3 có ba truy vấn PCB, 3 URL được thêm cuối bài, không tự xếp mức rủi ro. Mô hình chưa gắn URL ngay trong từng mục; câu 3 sót 1/2 máy và 2/10 vật tư. Không kiểm thử browser.

### 2026-12-16 — Test ba báo cáo Work Dev

- Test ASGI trong container, tài khoản giả lập, nguồn thật, ẩn danh/thay số liệu trước khi tổng hợp bằng model thật. Không kiểm tra browser hay phiên đăng nhập thật. 83 test mục tiêu đạt. Ba câu đều kết thúc SSE, lặp câu web cũng hoàn tất.
- Câu 1 thiếu factory_lot_report nên chỉ thấy máy và vật tư trùng. Câu 2 chọn Lot thiếu BOM dù có ứng viên tốt hơn. Câu 3 truy vấn web OEE chung, không có URL trong nội dung cả hai lần, có nhận định rủi ro thiếu cơ sở. Cần tách thiếu bằng chứng khỏi rủi ro sản xuất.

### 2026-12-16 — Áp dụng pilot mở rộng trên Dev

- Đối chiếu manifest, số dòng, integrity, FK, nguồn và batch; xác minh báo cáo trên staging trước backup và thay cặp khi app Dev dừng. Health đạt sau start. Không commit/push.
- 83 test mục tiêu đạt. Smoke backend Dev đọc được BOM và phiên bản kế hoạch cùng Lot, kịch bản tồn với nhu cầu giả định, và mã máy trùng qua MMS Views. Không kiểm thử LLM/UI. Không dùng danh mục Oracle MMS thay Views, không suy đạt QA từ mã.

### 2026-12-16 — Pilot P0–P2, chỉ Dev

- `scripts/oracle_ops.py` + `scripts/oracle-nightly.sh`: cron 02:15 UTC+7 trên máy AI, chỉ export-dev, bỏ qua khi thiếu cấu hình. Đã thử nhánh chờ reader. Cần người vận hành chạy pilot; chưa kiểm chứng truy vấn mở rộng với Oracle thật.
- `work_factory.py`, `work_sample.py`, `work_links.py`, `work_agent.py`, `main.py`, nhãn Work: đối chiếu máy theo Lot, báo cáo Lot, kịch bản tồn có điều kiện. Smoke Dev qua registry: trùng mã máy, tồn theo mã có dữ liệu, MMS trạng thái một phần, downtime không tìm thấy. Không gọi LLM.
- Harness full 1352 backend, 176 frontend; build frontend, restart Dev và health đạt. Không thay dữ liệu live, chưa commit. Phần mở rộng chỉ test fixture; xem tài liệu bàn giao mục 14.

### 2026-12-16 — Production MKHC đã chuyển sang bộ Oracle riêng

- Main và Dev chạy `dc9256d`. Đã kiểm tra cả hai SQLite đúng target prod, cùng batch, backup MES và ghi nhận WMS trước đó chưa có. Chỉ dừng/start app Production. Không sao chép dữ liệu Dev.
- Health hai app đạt; smoke qua Work Production đọc được Lot và dòng tồn theo mã vật tư. MMS phản hồi PARTIAL cho máy mẫu, downtime NOT_FOUND. Không gọi LLM; chưa có nhật ký giao dịch và chưa chứng minh máy mẫu thuộc Lot.

### 2026-12-16 — Áp dụng snapshot Oracle trên Dev

- Chủ dự án xác nhận owner WMS thuộc MKHC. `oracle_stage.py --prepare-mkhc` tạo bản sao sau verify, giữ nguyên staging; với job mới đặt `MES_ORACLE_DSN` trên máy AI. Áp dụng cặp mới khi app Dev dừng, giữ backup cục bộ. Không thay Production bằng dữ liệu Dev.
- Full harness: 1340 backend, 176 frontend. Smoke Dev sau khi app healthy: MES đọc được, WMS trả dòng tồn theo mã vật tư cùng batch. Smoke đầu gọi `_run` sai tiền tố, chạy lại qua registry MMS: trạng thái máy PARTIAL, lịch sử dừng NOT_FOUND, không diễn giải thành không dừng. Chưa gọi LLM.

### 2026-12-16 — Khảo sát Oracle vòng 2 và công cụ staging (chưa commit)

- Kết quả tổng hợp và thiết kế: `Markdowns/ORACLE_MES_HANDOFF.md` mục 11. Đọc được 6 bảng WMS; Lot duy nhất; nhật ký giao dịch WMS timeout; chưa có số giao mã Oracle.
- Mới: `scripts/oracle_stage.py` + `tests/test_oracle_stage.py`; `import_mes_wms.py` tách `plan_from_rows`, thêm cờ `oracle_stage` (mặc định giữ hành vi cũ); validator WMS từ chối bộ `plant_id=UNCONFIRMED` nếu không bật cờ.
- Kiểm chứng: 10 test staging, vòng SSH dữ liệu tổng hợp, `harness-check.sh full` (1.339 backend, 176 frontend). Chưa chạy trích xuất Oracle thật (cần người vận hành đăng nhập); không thay DB Dev/Production, không restart, không commit.
- Dev runtime cùng thời điểm: MES đọc được, WMS tương thích, MMS mốc 2026-12-11. Production không kiểm tra trong phiên này (hook chặn cổng 8001).

### 2026-12-16 — Chọn mẫu Work liên hệ thống và chuẩn bị Production

- Đường hỏi Lot bất kỳ + MES/WMS: đọc view có kiểm soát, không cần gọi LLM phụ cho MES; nhánh MMS và truy vấn web công khai chạy độc lập. Đối chiếu mã vật tư ở backend; không suy quan hệ máy–Lot; vật tư theo tháng và trạng thái máy null là dữ liệu một phần.
- 110 test Work/WMS/SSE/Compose đạt. Dev smoke qua hàm điều phối thật: có Lot, WMS, MMS và 4 nguồn web, không đưa bản ghi vào model. Production trước triển khai thiếu snapshot WMS và view công đoạn MES; không import dữ liệu. Không kết luận nguyên nhân gốc của timeout MES trước đây.

### 2026-12-16 — Giữ trước GPU cho embedding/OCR (main 888dba0)

- `src/rag/gpu_reserve.py` + `GPU_RESERVE_MB` (Production 2048 trong `docker-compose.web.yml`, mặc định tắt): sau khi nạp mô hình, cấp phát rồi thả một khối để PyTorch giữ trong cache của tiến trình. Lùi nửa kích thước nếu không đủ, không làm app lỗi. Production: tiến trình Meibook từ ~1,8 GiB lên ~3,7 GiB GPU, giữ ổn sau 2 truy vấn, 0 OOM, 0 lần khởi động lại.
- **Giới hạn:** chỉ giữ được phần đã cấp phát trong tiến trình; không chặn tiến trình khác chiếm phần còn trống trước khi app khởi động, và mất khi container dừng. Docling VLM (không dùng) có gọi `empty_cache`. Chưa thử OCR PDF scan lớn. Muốn đảm bảo thật thì giảm `gpu_memory_utilization` của vLLM.

### 2026-12-16 — Đổi tên model và khóa LLM (main 27b622b)

- `hingon` → `vtea-1.2-mini` (gateway + nhãn); giữ id `hingon`/alias `chat-hingon`. Dev và Production đã pull/triển khai: LiteLLM và app recreate; Chat/Work với cả hai model `fallback:false`. Khóa API do người vận hành tự đặt trong `.env.docker` (không ghi vào repo).
- **Cổng LiteLLM Production:** host port lấy từ biến shell `LITELLM_PROXY_PORT` (mặc định 4000), không từ `.env.docker`. Production dùng 4002, nên mọi lần recreate LiteLLM phải chạy `LITELLM_PROXY_PORT=4002 docker compose -f docker-compose.web.yml up -d --force-recreate --no-deps litellm`. Lần recreate đầu bị lộ cổng 4000 và đã sửa lại.
- App Production đã quay lại GPU (2026-12-16, GPU còn ~5,7 GiB trống): recreate chỉ với `docker-compose.web.yml`. Nếu app lại OOM khi nạp BGE-M3 (vLLM giữ ~90 GB, tiến trình khác dao động), recreate lại với `-f ~/meibook-prod-cpu-override.yml` (tệp vẫn còn trên server, ngoài Git).

### 2026-12-16 — Triển khai Production (main 18c0c3d)

- Server `mkacai-server` (`~/Code/VLLM-PD`, project `vllm-pd`): sao lưu diff cũ, proxy MMS cũ (`mms_agent.py`) và `frontend/dist` vào `~/backup-prod-20261216-pre-8155258` (kèm `previous_head.txt` = 3b9d62c), `git pull --ff-only`, rsync `frontend/dist` build từ máy Dev (server không có Node), recreate riêng `meibook-web`, restart riêng `meibook-litellm` để nạp alias `chat-*`. Không đụng Qdrant, vLLM, Grafana.
- **GPU server gần đầy** (vLLM ~90 GB + tiến trình khác, còn <1 GB): app OOM khi nạp BGE-M3, khởi động lại liên tục. Giải pháp tạm: `~/meibook-prod-cpu-override.yml` (ngoài Git) đặt `EMBEDDING_DEVICE/DOCLING_DEVICE=cpu`, dùng `docker compose -f docker-compose.web.yml -f ~/meibook-prod-cpu-override.yml ...`. **Mọi lần recreate sau phải dùng cả hai `-f`.** Truy vấn tài liệu của khách ~5 s.
- Kiểm tra: health/ui-config/auth-config đạt; đăng nhập sai 401, origin lạ 403, `/auth/register` 410, truy vấn không đăng nhập 401; Chat và Work khách trả lời. Cờ Production: Chat/Work/đăng nhập bật, HTTP LAN cho phép với origin `http://192.168.10.253:8001`.
- **Chưa làm / cần người vận hành:** `MMS_VIEW_API_URL`/`MMS_VIEW_API_KEY` trong `.env.docker` của server (tool MMS chưa bật); tìm web chưa bật (không có `CHAT_WEB_API_KEY`); WMS/CCTVAI không có dữ liệu trên Production; chưa thử đăng nhập nhân viên thật hay gửi email reset thật. Rollback: pull về 3b9d62c, khôi phục diff trong thư mục sao lưu, recreate.

### 2026-12-16 — Hoàn thiện đăng ký, đăng nhập và quên mật khẩu

- Backend dùng một kho `EmployeePasswordStore`; nhận email công ty hoặc mã 6 số (`identifier`, vẫn tương thích `email`). Chưa có tài khoản hoặc còn cờ lần đầu thì đặt mật khẩu mới và vào ngay; reset đúng mã cũng tạo/cập nhật tài khoản và vào ngay. `/auth/register` cũ trả 410 khi bật đăng nhập nhân viên. Đổi mật khẩu có CSRF, không cần email, giữ phiên hiện tại và thu hồi phiên khác.
- Reset không thay mã hiệu lực khi thư chưa được nhà cung cấp chấp nhận; phản hồi gồm `retry_after`/`expires_in`; mã sai, hết hạn, hết lượt, đã dùng, gửi lỗi có mã riêng. Chỉ lần đăng nhập/kích hoạt/đổi mật khẩu thất bại bị tính; có `Retry-After`. Frontend có nút gửi lại và đếm ngược, đổi định danh, dán mã có khoảng trắng, khôi phục bản nháp văn bản cùng tài khoản khi 401.
- Kiểm chứng: backend 1317 đạt, frontend 176 đạt, build, restart app Dev; Chrome desktop/mobile với phản hồi xác thực giả, không gửi email thật. Chưa thử Gmail thật, tài khoản thật, nhiều tab thật hoặc dữ liệu cũ ở `accounts.sqlite` (không tự chuyển).

### 2026-12-16 — Tối giản Meibook, loại giao diện Work cũ

- Thay app shell, bỏ các tab nghiệp vụ cũ, CSS và test chỉ dành cho chúng. Giữ API nghiệp vụ, không khẳng định Work agent thay thế đủ các hành động cũ. Không đổi phân quyền. Tách CSS robot và đăng nhập, giữ 3D + giảm chuyển động; menu tài khoản, đổi mật khẩu qua OTP, toolbar gọn, composer giữa trang, tách lịch sử Work theo người dùng, menu xuất tệp, giữ cảnh báo chưa xác minh. Khảo sát tải riêng, sửa tràn ngang mobile. Dữ liệu hồ sơ trả về chỉ còn các trường cho menu và điền khảo sát.
- Dev: frontend build, backend restart, `/ui/config` trả cả ba cờ bật. Chromium với fixture login/OTP/stream, không gửi mail hoặc hỏi dữ liệu thật: 1440×900, 390×844, 768×1024 đăng nhập, Chat/Work, trả lời, menu tải xuống, menu cá nhân, dialog, QA không tràn ngang; đã thử đổi theme, JA, quyền guest, Escape, F5 và xóa lịch sử khi đăng xuất. 172 test frontend và 1310 test backend mặc định đạt. Số test frontend giảm do loại bỏ các test của module Work đã bỏ. Bản lưu trước thay đổi ở `/tmp/meibook-ui-before-ZZxL77/frontend.tar.gz` (tạm thời).

### 2026-12-16 — Sửa liên kết MES/WMS và bổ sung MMS/WMS

- Đổi planner, thêm tra cứu theo tháng và đối chiếu chính xác. Không suy từ mã thành phẩm; giới hạn 4 mã vật tư và báo thiếu nếu cắt. Bổ sung test mã khác nhau, không có header phù hợp, lặp từ Lot và kiểm soát guest. Cập nhật khảo sát `Markdowns/MMS_SCHEMA_SURVEY.md` và benchmark giả.
- Kiểm tra chỉ đọc với dữ liệu Dev qua helper, không gửi bản ghi vào model. Work + SSE 69 đạt; harness full 1307 backend, 295 frontend đạt. App Dev đã restart, healthy. Benchmark model thật trên dữ liệu giả 8/9; offline không đạt khi chạy chung nhưng đạt khi thử riêng, chưa kết luận ổn định.

### 2026-12-15 — Điều phối Work và khảo sát schema MMS

- Khảo sát 16 view + anchor MMS (chỉ tên cột/kiểu) → `Markdowns/MMS_SCHEMA_SURVEY.md`. `machine_id` là khóa nội bộ MMS; không có khóa Lot/product/process/line nối MES; `material_id`↔WMS chưa kiểm chứng.
- `src/api/work_plan.py`: một Lot rõ ràng → tra `product_id` MES có cấu trúc → mới gọi WMS; MMS chạy song song chỉ khi người dùng nêu mã máy; không suy máy từ Lot. Test Work 46 đạt.
- Model thật + dữ liệu giả 5 câu: 4/5 theo bộ chấm; câu “máy xử lý lot đó” bị chấm sai kỳ vọng — hành vi đúng (tra WMS, báo MMS chưa thể xác định máy).

### 2026-12-15 — Sửa lỗi đăng nhập lần đầu qua địa chỉ khác, ẩn sidebar, ignore CSV

- Nguyên nhân người dùng không vào được: log cho thấy các lần đăng nhập từ `100.98.113.112` (Tailscale) bị 403 vì origin không có trong danh sách; UI gộp mọi lỗi thành "Email hoặc mật khẩu không đúng". Ở chế độ test `EMPLOYEE_AUTH_ALLOW_HTTP`, router nay chấp nhận origin `http://<Host header>` (cùng host với trang), vẫn từ chối origin lạ và `https://` hạ cấp; mặc định (cờ tắt) vẫn nghiêm ngặt. Mã nhân viên đúng nay đưa tới bước đặt mật khẩu mới.
- `listnhansu.csv` đã thêm vào `.gitignore`. Màn hình đăng nhập Chat ẩn sidebar và nút menu (`.is-signed-out`).
- Kiểm chứng: test router/store đạt; frontend 295 đạt; smoke Dev qua `192.168.10.20:8002` và `100.98.27.114:8002` → 403 PASSWORD_CHANGE_REQUIRED, origin lạ 403; Chrome headless: sidebar ẩn, mã nhân viên → bước mật khẩu mới → vào (bước lưu được giả lập, không đổi mật khẩu thật).

### 2026-12-15 — Kích hoạt hàng loạt tài khoản và CSV nhân sự

- `EmployeePasswordStore.provision()` + cột `must_change`: đã tạo 159/159 tài khoản trên Dev (email công ty + mật khẩu ban đầu là mã nhân viên). Tài khoản cấp sẵn **không đăng nhập thẳng được**: đăng nhập đúng mã nhân viên trả 403 `PASSWORD_CHANGE_REQUIRED` (không cấp phiên) và UI chuyển sang đặt mật khẩu mới; `activate` hoặc reset xóa cờ. Mật khẩu ban đầu vẫn dễ đoán và danh sách mã nằm trong `listnhansu.csv`, nên người khác có thể đổi mật khẩu trước chủ tài khoản.
- `listnhansu.csv` (gốc repo, chưa bị `.gitignore`, quyền 600): `employee_id,full_name,email`, 159 dòng; là dữ liệu HR thật, không được commit.
- Kiểm chứng: test store/router/reset/session/ownership đạt; frontend 295 đạt; smoke Dev qua `http://192.168.10.20:8002`: mã nhân viên → 403 PASSWORD_CHANGE_REQUIRED không cookie, mật khẩu sai 401, activate với mã sai 400. Chưa đăng nhập thật bằng tài khoản nhân sự.

### 2026-12-15 — Kích hoạt MMS Views trên Dev

- Recreate riêng app sau khi người dùng cấp cấu hình. Health healthy, mms_tools=true. 11/11 tool có anchor: 3 VERIFIED, 7 NOT_FOUND theo bộ lọc, 1 PARTIAL. Test MMS + links 14 đạt. Guest mã giả: lần đầu SSE error, hai lần sau done, NOT_FOUND đúng.
- Model thật, dữ liệu giả: thử nghiệm chéo MMS/MES/WMS đầu thiếu mock liên kết; chạy lại với đủ mock, 1/2 đúng đủ, một trường hợp không thử lại WMS sau khi lấy mã hàng từ MES. Chưa kiểm chứng JOIN thật.

### 2026-12-15 — Cho phép HTTP qua IP LAN khi test

- Theo yêu cầu (đang test): `EMPLOYEE_AUTH_ALLOW_HTTP=true` trong `docker-compose.dev.yml`, origin `http://192.168.10.20:8002` được thêm; đăng nhập, kích hoạt và quên mật khẩu chạy được qua HTTP thường (cookie không `Secure`). Mặc định code/env example vẫn là `false` (HTTP ngoài localhost bị từ chối). Proxy HTTPS `:8443` vẫn còn nhưng không bắt buộc. Mật khẩu và mã khôi phục đi không mã hóa trên LAN: chỉ chấp nhận khi test, phải tắt cờ trước khi dùng thật.
- Kiểm chứng: 9 test router đạt (có test chế độ HTTP LAN và test mặc định vẫn nghiêm ngặt); frontend 294 đạt; smoke Dev qua `http://192.168.10.20:8002`: config báo `insecure_http_allowed`, creds sai 401, reset email lạ 200 chung, origin lạ 403.

### 2026-12-15 — Ownership của session, upload và report

- `src/api/session_ownership.py`: bảng `session_owners` (SQLite `data/session_owners.sqlite`); lần đầu dùng session UUID sẽ gán chủ sở hữu (principal, khách = `guest`), mọi người khác nhận 403 `SESSION_NOT_OWNED`. Áp dụng khi `EMPLOYEE_AUTH_ENFORCED`: tạo/đọc/xóa session, upload, xóa tệp, `/sources/preview` (upload), `/query`, `/query/stream`. `/reports/{id}` trả 404 nếu artifact thuộc nhân viên khác. Ba proxy MSM/5M1E/Abnormal tách map session→thread theo principal (`scoped_session_key`).
- Kiểm chứng: 8 test mới (store, đóng lại/khởi động lại, release, guest, agent threads); backend 1285 đạt (bỏ qua `tests/test_work_links.py` của phiên khác — import module `work_links` chưa tồn tại làm lỗi collection); smoke Dev với owner giả: GET/upload/DELETE/query vào session của người khác đều 403, khách tự tạo session dùng bình thường, report ID lạ 404; đã dọn dòng thử.
- Giới hạn: khách dùng chung một owner `guest` (không có danh tính) nên khách có UUID của khách khác vẫn truy cập được; session tạo trước đây (chưa có chủ) sẽ do người dùng đầu tiên chạm vào nhận; chat attachments đã khóa theo employee_id qua verifier; chưa kiểm thử với hai nhân viên thật đăng nhập đồng thời.

### 2026-12-15 — Hợp nhất Work Dev

- Baseline: Work 28 đạt, frontend 292 đạt, backend 1265 đạt / 2 lỗi `test_compose_ollama_routing` (vẫn giả định Dev dùng chung bridge Production). Tái hiện multipart 422, form có body bỏ qua file, 11 schema MMS trùng ở phạm vi tổng hợp.
- Work β duy nhất trên Dev, giao diện nguồn và trạng thái VI/JA, bỏ nút web, dùng chung upload Chat. Recreate app và build; Chrome guest đọc tệp giả, hỏi tiếp, mở nguồn, không lỗi JS, mobile 390px không tràn. API đọc đúng mã ảnh và trả mã trong tệp cùng 4 nguồn web. Backend Work + SSE 57 đạt. Điều chỉnh kiểm thử bridge cho hai máy độc lập, không đổi routing.
- Benchmark `scripts/benchmark_work_synthetic.py` qua model thật với backend giả: 8/9 hai lần, không bịa số nhưng bỏ qua yêu cầu WMS. Sau retry một lần khi bỏ qua lệnh tra cứu đích danh, đạt 9/9 một lần. Chưa đại diện dữ liệu thật. Không benchmark HR thật hay MMS live.
- `lookup_work_links` chỉ đếm khớp chính xác, không kết luận cùng thực thể; mã máy/chuyền cần map sang danh sách process_id, mã phòng ban sang nhãn HR. Cấu hình trống đến khi có bảng đối chiếu. Không thay đổi Production.

### 2026-12-15 — LAN HTTPS và quên mật khẩu

- SSH tới NemoClaw (`100.101.211.84`, chỉ đọc `docs/meibook-office.md`): luồng Gmail của NemoClaw gọi ngược về Meibook (`lab-ssh` → `scripts/meibook-office`), nên dùng trực tiếp `GmailSender`; không sao chép token, không sửa server. Container Dev có `GMAIL_SEND_ENABLED` và token tồn tại; chưa gửi thư thử.
- Thêm `tls-proxy` (alpine/socat) vào `docker-compose.dev.yml`, router nhận nhiều origin, quyết định HTTPS/cookie theo scheme của `Origin` (không phụ thuộc header proxy), `PasswordResetService.consume(..., apply=)` cập nhật mật khẩu và thu hồi phiên trong cùng giao dịch; khóa HMAC tự sinh `data/employee_reset.key` (0600, trong container). Frontend: bước quên mật khẩu, cảnh báo HTTP qua IP LAN.
- Kiểm chứng: 28 test xác thực backend đạt; frontend 294 chạy, trong đó 1 test Work β của phiên khác đang fail; smoke Dev qua `https://192.168.10.20:8443`: health 200, Origin HTTP 403, creds sai 401, reset email lạ 200 generic không gửi thư, reset từ HTTP 403, mã sai 400, ID giả 401; Chrome headless (mô phỏng) chạy được luồng reset và liên kết HTTPS. Harness full: backend có 10 lỗi — 2 Compose/Ollama cũ + 8 trong `test_work_agent.py`/`test_work_mms.py` do phiên khác vừa sửa các test đó lúc 19:09 (không thuộc phần đăng nhập).

### 2026-12-15 — Hoàn thiện đăng nhập email/mật khẩu (Dev)

- Thêm `src/api/principal.py`, middleware đọc phiên trong `main.py`, router `/auth/password`, form `PasswordLogin.jsx`, `password-login.js`; Compose Dev bật `EMPLOYEE_PASSWORD_AUTH_ENABLED/ENFORCED` (mặc định tắt ở code/env example).
- Kiểm chứng: smoke Dev — `/auth/employee` ID thường 403, khách 200, `/query` với ID giả không phiên 401, activate sai mã 400, sai Origin 403; Chrome headless (phản hồi mô phỏng): form mật khẩu → bước đặt mật khẩu lần đầu → báo lỗi ngắn → vào hệ thống, không JS error. Frontend 292 đạt; backend 1265 đạt, 2 lỗi Compose/Ollama có sẵn từ trước.
- Chưa chạy đăng nhập thật bằng tài khoản nhân sự thật (để không tạo mật khẩu cho người thật). Quên mật khẩu qua email chưa làm: chưa có kênh gửi thư an toàn.

### 2026-12-15 — Tích hợp thử nghiệm phiên và mã khôi phục

- Router password độc lập nay sử dụng kho phiên SQLite, kiểm tra lại liên kết email/danh bạ, khôi phục CSRF bằng POST có kiểm tra origin; test xác nhận phiên tồn tại sau khởi tạo lại router và đăng xuất. Chưa nối router vào app.
- Thêm primitive mã khôi phục HMAC, hết hạn, giới hạn lượt thử và tiêu thụ một lần; sender được mock. Chưa nối gửi mail hay thao tác đổi mật khẩu có giao dịch; chưa kiểm tra server ngoài hoặc gửi thư.
- Audit read-only cho thấy query, chat/work, proxy, upload/preview, report và conversation session vẫn tin employee ID hoặc thiếu kiểm tra owner. Chưa bật tính năng để tránh tạo cảm giác an toàn giả; cần chuyển toàn bộ ranh giới quyền và cô lập guest trước rollout.
- Test router/store/reset: 16 đạt; harness quick đạt, frontend 286 đạt. Không thay đổi danh bạ thật, build, restart hoặc deploy.

### 2026-12-15 — Tiếp tục router và kho phiên

- Router thử nghiệm chấp nhận kích hoạt bằng mã nhân viên như yêu cầu và cho phép HTTP localhost chỉ khi cấu hình tường minh; chưa nối vào app. Cách kích hoạt này có nguy cơ chiếm tài khoản trước chủ sở hữu.
- Thêm kho phiên SQLite độc lập, lưu hash session/CSRF, hỗ trợ hết hạn, thu hồi và kiểm tra lại danh bạ. Chưa tích hợp kho phiên vào router hoặc các API; router hiện vẫn dùng phiên process-local. Không thay đổi dữ liệu thật, gửi mail, build hay restart.
- Test router/store/kho phiên: 9 đạt; harness quick trước khi thêm kho phiên đạt (286 frontend tests). Google và cơ chế đăng nhập runtime không đổi.

### 2026-12-15 — Tiếp tục nền đăng nhập email

- `lookup_by_email` nay từ chối email trùng thay vì chọn một nhân viên bất kỳ; test tái hiện thất bại trước sửa và đạt sau sửa.
- Thêm router thử nghiệm độc lập `src/api/employee_password_auth.py` và test. Router chưa nối vào app: hiện yêu cầu proof kích hoạt riêng, chỉ hỗ trợ origin HTTPS, và lưu phiên trong bộ nhớ process; các lựa chọn này chưa khớp luồng đã chốt (mã nhân viên lần đầu, Dev localhost, phiên bền vững) nên phải sửa trước khi tích hợp. Các API hiện tại vẫn tin employee ID.
- Test router/store/lookup: 8 đạt; các test lookup/directory/Google/store trước đó: 17 đạt; harness quick đạt với 286 frontend tests. Không thay dữ liệu, cấu hình gửi mail, build, restart hay kết nối server bên ngoài.

### 2026-12-15 — Khởi đầu chuyển sang email/mật khẩu

- Người dùng tạm hoãn Google; yêu cầu dùng email và mã nhân viên ban đầu, bắt buộc đổi mật khẩu, giữ guest, khôi phục qua email. Đã chấp nhận rủi ro mã ban đầu dễ đoán.
- Thêm `src/auth/employee_password_store.py` và test synthetic: hash PBKDF2, khóa trùng email/ID, không kích hoạt lại, không nhận guest. Module chưa nối vào API; caller phải xác minh danh bạ và rate limit. Chưa cập nhật danh bạ, chưa gửi thư, chưa chạm server bên ngoài, chưa build hoặc restart.
- Test baseline trước sửa: 14 đạt; sau sửa: 16 đạt. `scripts/harness-check.sh quick` đạt, gồm 286 frontend tests. Việc xác thực session, ràng buộc endpoint, UI và reset email còn chưa làm.

### 2026-12-15 — Sửa Work β không mở được

- Nhấn Work β làm trắng trang: `ChatWorkspace.jsx` tham chiếu `workBetaModels` chưa được khai báo. Dùng catalog `workModels` sẵn có; sau đăng nhập phát hiện thêm `Globe2` và `ExternalLink` thiếu import, đã bổ sung.
- Xác minh Chrome headless trên Dev `:8002`: phiên sạch → nhấn Work β → đăng nhập guest → gửi câu chào tổng hợp → nhận câu trả lời, không có JS exception. Regression `frontend/test/work-beta-render.test.js`: 2/2; frontend 286/286; Vite build đạt (warning bundle >500 kB). UI đã build vào `frontend/dist` mount Dev; không restart backend. MMS Work vẫn chưa cấu hình key, QA chưa thuộc Work β.
- Lưu ý: build frontend theo source working tree hiện tại cũng đưa phần UI Google login đang phát triển vào bundle Dev; backend Google login chưa được xác minh end-to-end, xem entry bên dưới.

### 2026-12-15 — Google login Dev (chưa hoàn tất)

- Thêm router Google, ánh xạ danh bạ, phiên cookie và UI thử nghiệm; bổ sung kiểm tra nonce trong claim có chữ ký. Google Client ID chưa cấu hình, chưa đăng nhập Google thật. API nghiệp vụ vẫn tin `employee_id` do client cung cấp; mã nhập tay có thể thuộc người khác.
- Kiểm chứng offline: 11 test backend Google/danh bạ đạt; 284 frontend test đạt; `scripts/harness-check.sh quick` đạt. Full harness: 1242 backend test đạt, 2 test Compose/Ollama thất bại do kỳ vọng route bridge không khớp cấu hình Dev hiện tại; frontend, pyflakes, whitespace, JSON, Compose đạt.
- Đã build frontend và restart app Dev trước các chỉnh sửa cuối; `GET /auth/google/config` trả disabled. Playwright thử mock chưa hoàn thành (timeout), không có bằng chứng luồng Google end-to-end. Cần hoàn thiện, kiểm tra lifecycle logout/khôi phục phiên và GIS đa giao diện, build lại và xác minh runtime sau đó.

### 2026-12-15 — Dừng trước khi bật các agent QA/MMS trên Dev

- Người dùng yêu cầu chạy toàn bộ module QA và MMS đã vendored trên Dev. Khởi động lại từ preflight: branch `dev`; Compose Dev hợp lệ; health Dev 200.
- Đã xác minh container `meibook-web-dev` tới các health endpoint agent ở `192.84.106.81:{8700,8701,8703,8704}` đều trả 200. Frontend đã có các tab MSM/5M1E/Abnormal/MMS. `main.py` ở checkout Dev hiện chưa mount MMS proxy; QA tab riêng đang `OFFLINE`.
- **Chặn bảo mật cần owner quyết định:** upstream MMS ghi rõ `no auth`, nhưng proxy MMS mới (đang sửa dở) chỉ gọi `verify_mkac_employee(employee_id)` rồi gửi câu hỏi tới upstream không xác thực; employee id không được truyền/ủy quyền ở upstream. Như vậy chỉ cần nhân viên được xác minh là mọi truy vấn MMS sẽ dùng cùng quyền endpoint unauthenticated. Upstream QA-Agent có thể phơi dữ liệu/báo cáo sản xuất; chưa có hợp đồng RBAC hoặc user-scoped access được xác minh. Không được bật endpoint hoặc gọi truy vấn nghiệp vụ trước khi xác nhận chủ đích và ranh giới quyền.
- MSM/5M1E/Abnormal cũng dùng shared service credentials trong các proxy Meibook; hiện chưa xác minh scope quyền của tài khoản dịch vụ và bảo đảm nó không cho vượt quyền từng nhân viên. Chỉ health probe đã chạy, chưa gửi câu hỏi nghiệp vụ.
- QA riêng Meibook dùng `/v1/jobs`, trong khi QA-Agent snapshot không có API đó; QA functionality chưa thể triển khai chỉ bằng cách mở các app hiện có.
- **Code chưa hoàn tất/kiểm thử:** `src/api/main.py` đã có các import và health-loop MMS dở dang; phải hoàn tất hoặc hoàn nguyên sau khi chốt bảo mật. `src/api/mms_agent.py` chưa tồn tại trong Dev. Không recreate app, không stage/commit/push. Không tuyên bố các module đã chạy.
- Đề nghị owner quyết định: (a) giữ shared service identity và chấp nhận rõ việc người dùng đăng nhập có thể truy cập theo scope tài khoản dịch vụ, hay (b) yêu cầu upstream xác thực/ủy quyền theo user hoặc cấp endpoint read-only, user-scoped trước khi tích hợp. Với QA jobs, cần xác định implementation/URL/API contract tương thích riêng.

### 2026-12-15 — Nhập snapshot agent platform vào Dev

- Xuất bằng `git archive` từ commit `790bffd` trên server, chỉ `agent/` và `knowledge/` (671 file), không mang thay đổi chưa commit, `.env`, dữ liệu, log hay Git lồng. Đặt dưới `agents/agent-platform/`; ghi nguồn, tree hash và cách cập nhật trong `VENDOR.md`. `.gitignore` con chỉ mở lại fixture upstream bị root bỏ qua; `.gitattributes` con giữ nguyên whitespace upstream.
- Module tests trên server **chưa chạy**: hook an toàn Meibook chặn lệnh Python qua SSH; không tìm cách né. Không chạy live eval hay thay đổi dịch vụ Production.
- Harness full trước commit: backend 1224 passed, 2 failed (`tests/test_compose_ollama_routing.py`, kỳ vọng host bridge/proxy không khớp Compose Dev có sẵn); frontend, pyflakes, JSON và Compose config pass. Whitespace upstream được xử lý bằng thuộc tính giới hạn trong vendor; chạy lại quick trước commit.

### 2026-12-15 — Cho phép tìm web cùng tệp đính kèm

- **Chat và Work:** bỏ quy tắc bỏ qua tìm web khi có tệp. Tìm kiếm chỉ gửi câu hỏi hiện tại do người dùng nhập (qua `clean_query`); không gửi văn bản/ảnh trong tệp hay lịch sử hội thoại. Kết quả web và nội dung tệp cùng vào context model để tổng hợp; có nguồn và `meta.web` bình thường. Work kiểm tra web disabled/unavailable trước khi đọc tệp/chạy model; khi tìm web bật, tắt tool `web_search` trong lượt đó để tránh tìm trùng.
- **UI:** bỏ trạng thái “tạm dừng vì có tệp”; ghi chú khẳng định chỉ câu hỏi, không gồm nội dung tệp/lịch sử, được gửi tới dịch vụ web.
- **Kiểm chứng:** `tests/test_chat_stream.py` + `tests/test_work_agent.py`: 111 passed; `scripts/harness-check.sh quick` PASS (whitespace, pyflakes, frontend, JSON). Compose `config -q` chưa chạy sau sửa app; chưa recreate Dev app/build frontend hoặc test trình duyệt; chưa commit.

### 2026-12-14 — Work Agent β: sửa khung, đo benchmark song song với đường cũ

- **Quyết định của chủ dự án:** chạy song song (không thay thế); khách được dùng Work nhưng chỉ có web + tài liệu public; dữ liệu qua alias `auto-model` (có fallback Azure đã được chủ dự án chấp thuận); làm trước khung agent + benchmark chéo miền.
- **Sửa lỗi khung đã có (`src/api/work_agent.py`, `work_tools.py`):** `research_docs` thiếu tham số `topic` trong schema; cờ `public_only` giờ do máy chủ đặt, mọi giá trị model gửi bị bỏ; khách dùng được `research_docs` nhưng chỉ `general_affairs` public; backend `chat_attachments` gọi sai `doc.used`; công cụ tệp chỉ xuất hiện khi có tệp.
- **Nguyên nhân MKAC kém (29→37/40):** công cụ tài liệu cắt chunk ở 800 ký tự và 2400 ký tự/kết quả, trong khi trung vị chunk là ~1070 và đáp án nằm ở vị trí 700–900. Nâng lên 1600/chunk, 5600/kết quả, 9000 tổng.
- **Các sửa khác:** câu hỏi tiếng Nhật được nhắc trả lời tiếng Nhật; `hr_directory` dự phòng bằng hồ sơ phòng ban (không có ID, chỉ liệt kê tên khi người dùng yêu cầu danh sách); model thỉnh thoảng trả nội dung rỗng (`finish=stop`) ⇒ thử lại tối đa 2 lần, sau đó trả lỗi trung tính `WORK_EMPTY_ANSWER` thay vì câu từ chối rò rỉ prompt (trước đây bị hiểu nhầm là từ chối).
- **Benchmark (Dev, `vtea-1.2`, `--endpoint work`, báo cáo `--omit-answers` vì câu trả lời HR có tên người):** 38/40 câu đơn miền (đường cũ 40/40; mọi lỗi của Work thay đổi giữa các lần chạy: ABS-05 trả lời thay vì từ chối, MES-SQL-04 rỗng trước khi sửa lần cuối), **7/8 chéo miền** (`eval/benchmark_work_crossdomain.json`; XD-07 tiếng Nhật trượt ở lần cuối, đạt ở lần trước). Trung vị ~2,5 s so với ~1,5 s của đường cũ. Mẫu nhỏ và không tất định ⇒ chưa đủ để thay đường cũ.
- **Kiểm chứng:** `tests/test_work_agent.py` + `test_work_tools.py` 20/20; `harness-check.sh full` PASS trừ **2 test cũ** `tests/test_compose_ollama_routing.py` (kỳ vọng Compose Dev khác với diff chưa commit của `docker-compose.dev.yml` — có service `ollama-proxy` và `172.17.0.1`; không phải thay đổi của phiên này). Dev: recreate riêng `app` để nạp `WORK_AGENT_ENABLED`, `/work/models` 200.
- **Việc còn lại:** chạy lặp benchmark (nhiều lần/câu) để đo độ dao động; kiểm tra khách bằng phiên thật; so sánh quyền theo phòng ban; kiểm tra UI Work β; xác nhận lại việc dữ liệu HR/MES/WMS đi qua fallback Azure; thêm test cho `work_tools` WMS/MES với dữ liệu giả. Chưa commit. Hai file kết quả benchmark mới nằm ở `eval/results/work_*.json` (không chứa nội dung câu trả lời).

### 2026-12-11 — Mặc định tối, bỏ chế độ theo hệ thống

- Áp dụng ngay từ HTML trước khi React chạy. Lựa chọn Sáng/Tối đã lưu được giữ nguyên; giá trị cũ `system`, không hợp lệ hoặc chưa lưu đều chuyển về Tối.
- Build Dev và `scripts/harness-check.sh full` đạt. Kiểm tra Chromium trên Dev: mở mới, chuyển từ `system`, giữ lựa chọn Sáng, đổi theme máy, chuyển qua lại Chat/Work và tải lại trang. Không commit hoặc triển khai Production.

### 2026-12-10 — Cố định nút đổi sáng/tối ngay bên cạnh Chat/Work

- Gom nút chuyển giao diện sáng/tối và bộ chuyển `Chat / Work` vào cùng một `.surface-dock` cố định ở góc trên bên phải trên cả hai chế độ (`frontend/src/main.jsx`, `frontend/src/chat/ChatWorkspace.jsx`, `frontend/src/chat/chat.css`); bỏ nút đổi theme trùng ở chân thanh bên Chat. Khi `CHAT_ENABLED=false`, nút đổi theme ở Work giữ nguyên vị trí cũ.
- Kiểm chứng: `scripts/harness-check.sh quick` PASS (273 frontend tests); mock Playwright 119/119; đo trên Dev thật qua 7 chiều rộng (320, 390, 700, 800, 900, 1024, 1440 px) xác nhận cả nút đổi theme lẫn nút Chat/Work trùng tọa độ và kích thước giữa hai chế độ, không chồng lấn; kiểm tra ảnh chụp desktop sáng/tối và điện thoại 390 px. Chưa commit.

### 2026-12-10 — Đưa RoamingRobot và hiệu ứng 3D của Work sang Chat

- **Dùng chung thành phần & trạng thái:** `frontend/src/chat/chat-presence.js` (thuần, có test) ánh xạ trạng thái thật của Chat (`ready`/`composing`/`working`/`answering`/`stopped`/`error`) sang cùng state machine của Work. `frontend/src/main.jsx` truyền `health`, `motion` và `onMotionChange` xuống `ChatWorkspace` để nút tắt/bật chuyển động đồng bộ giữa hai chế độ.
- **Robot & 3D trong Chat:** `ChatWorkspace.jsx` gắn `RoamingRobot` (chỉ mount khi `active`), `NeuralCore` (`kind="dock"` WebGL2/CSS 3D) ở màn chào, 4 thẻ gợi ý đổi sang `.task-card` với spotlight + 3D tilt (`spotlightVars`), thanh đỉnh thêm `LivePresencePill` + `MotionToggle` + đường viền năng lượng phản ứng trạng thái, ô nhập thêm vầng sáng gradient theo độ dài nháp và tia quét khi đang stream, mỗi tin nhắn trợ lý có `.message-avatar` để robot đậu vào.
- **Tương thích Work:** mở rộng `robotAnchorSelectors` trong `frontend/src/robot-path.js`, `RoamingRobot.jsx` và `AgentRobot.jsx` bằng fallback selector cho Chat (giữ nguyên thứ tự ưu tiên Work).
- **Kiểm chứng:** `scripts/harness-check.sh quick` PASS (273 frontend tests); mock Playwright 118/118 (thêm kiểm tra NeuralCore dock, robot đậu home/card/composer/message, 3D tilt, đồng bộ `motion=false` giữa Chat và Work, chỉ 1 robot hoạt động); chụp ảnh Dev thật sáng/tối + mobile 390px và kiểm tra nút Chat/Work trùng tọa độ (390/800/1024/1440 px, 0 chồng lấn). Chưa commit.

### 2026-12-10 — Đồng bộ nền và vị trí chuyển Chat/Work

- Chat dùng các biến màu nền, chữ và bề mặt của Work. Trên điện thoại, thanh công cụ Work có hàng riêng để bộ chọn module không bị ép hẹp.
- Đã so sánh hai giao diện sáng/tối trên Dev. Với bản build cuối, đo bằng Chromium ở chiều rộng 320, 390, 700, 800, 900, 1024 và 1440 px: nút trùng tọa độ giữa hai chế độ, không phát hiện chồng lên điều khiển Work trong bài đo.

### 2026-12-10 (đêm muộn) — Chat xuất Word / Excel / PDF / PowerPoint

- **Nguyên nhân gốc:** system prompt không nói cho model biết giao diện có nút xuất file nên model hay đáp "không tạo được file"; PDF và PowerPoint thì chưa có.
- **Backend:** `POST /chat/export` nhận thêm `format: pdf | pptx` (`src/api/chat_export.py`, `chat_stream.py`). PDF: PyMuPDF `Story` (A4, số trang, nhúng chỉ glyph dùng tới bằng `subset_fonts` ⇒ ~80 KB thay vì ~3 MB); chữ Việt dùng font DejaVu đi kèm trong `src/api/export_fonts/` (kèm giấy phép), tiếng Nhật rơi về font CJK dựng sẵn của MuPDF. PowerPoint: python-pptx 16:9, slide bìa = tiêu đề cuộc trò chuyện, mỗi `#`/`##` là một slide, nội dung dài tự chia "(2)", bảng thành bảng thật (≤9 dòng/slide, lặp tiêu đề), code là khung đơn cách. Không có link/ảnh/macro/công thức; HTML được escape.
- **System prompt:** khi `CHAT_EXPORT_ENABLED` có `EXPORT_RULES` — nói về các nút Tải Word/PDF/PowerPoint/Excel, bảo model soạn đủ nội dung rồi nhắc bấm nút, không nói "không tạo được tệp".
- **Frontend:** `ChatWorkspace.jsx` có thêm nút Tải PDF và Tải PowerPoint (Excel vẫn chỉ khi có bảng); hàng nút tự xuống dòng trên màn hình hẹp.
- **Kiểm chứng:** harness full PASS (backend 1202, frontend 270); mock Playwright 107/107; Dev thật: cả 4 định dạng tải về hợp lệ (`file` nhận đúng Word/Excel/PDF/PowerPoint), hỏi Hingon/dự phòng "xuất PowerPoint/PDF" ⇒ model soạn nội dung và nhắc bấm đúng nút. **Chưa render được PPTX bằng PowerPoint/LibreOffice** (máy không có) — mới kiểm bằng python-pptx; nên mở thử 1 file thật. Chưa commit.

### 2026-12-10 (đêm muộn) — Phím ↑/↓ gọi lại prompt cũ trong ô nhập Chat

- `frontend/src/chat/prompt-history.js` (thuần, có test) + `ChatWorkspace.jsx`: ↑ gọi lại prompt đã gửi (mới nhất trước, gộp mọi cuộc trò chuyện của tab này, tối đa 100, bỏ trùng liên tiếp), ↓ đi tiếp và trả lại bản nháp đang gõ. ↑ chỉ bắt đầu khi ô trống hoặc con trỏ ở đầu; khi đang duyệt prompt nhiều dòng, ↑/↓ chỉ chạy ở dòng đầu/cuối. Gõ chữ, gửi, đổi người dùng ⇒ thoát chế độ duyệt; bỏ qua khi đang gõ IME; không đụng tới Shift/Alt/Ctrl/Cmd+mũi tên.
- Kiểm chứng: frontend 270 test; mock Playwright 104/104 (gồm duyệt qua nhiều chat, giữ bản nháp, không chiếm phím khi con trỏ ở cuối nháp, gửi lại prompt đã gọi, gõ để thoát duyệt); `frontend/dist` Dev đã build lại. Chưa commit.

### 2026-12-10 (đêm muộn) — Bỏ nút bật/tắt Tìm web

- **Hành vi mới:** Chat luôn gửi `web_search=true` khi máy chủ báo `web_search` sẵn sàng; **không còn nút/tuỳ chọn** và `web-pref.js` (+ test) đã xóa. Có tệp đính kèm ⇒ máy chủ vẫn bỏ qua tìm web (ghi chú tạm dừng giữ nguyên). Lỗi tìm web (kể cả exception bất ngờ) ⇒ `src/api/chat_stream.py` bắt lỗi, trả lời không có kết quả web (model được báo "không có kết quả", không bịa nguồn); không lộ chi tiết lỗi.
- **Kiểm chứng:** harness full PASS (backend 1184, frontend 263); mock Playwright 93/93; Dev thật: Hingon + web ⇒ meta.web.results=4, có sources, done; E2E thật 9/10 (chỉ lệch câu ghi chú "đọc một phần" của file dài, phụ thuộc cách model diễn đạt). Chưa commit.

### 2026-12-10 (đêm muộn) — Bộ chọn model cho Chat

- **Yêu cầu:** chọn model trên trang Chat, tên rõ ràng; riêng fallback chỉ hiện nhãn `81-CuoiVoiDiHoc` (cả khi tự rơi fallback lẫn khi chọn thẳng; không có biểu tượng/ghi chú "đám mây").
- **Backend:** `src/api/chat_stream.py` + `src/api/config.py` — allowlist `CHAT_MODELS` (`vtea`→`chat-vtea`, `hingon`→`chat-hingon`, `fallback`→`azure-chat-fallback`); `model_id` ngoài danh sách → 422; `/health.chat.models` chỉ có id+nhãn; SSE thêm `{"type":"model","model","model_id","fallback"}`. Phát hiện fallback bằng header `x-litellm-model-id` đối chiếu id deployment của `azure-chat-fallback` lấy từ LiteLLM `/model/info` (cache 300 s); thiếu dữ liệu ⇒ không bao giờ khẳng định fallback. Không lộ tên Azure/alias/endpoint ở SSE, lỗi, `/health`.
- **LiteLLM:** `general-chat` → `chat-vtea` + `chat-hingon` (tên model là literal, cùng gateway/khóa); fallback Azure **vẫn TẠM THỜI** (xóa 2 dòng `chat-*` trong `router_settings.fallbacks` để trở lại local-only).
- **Frontend:** `frontend/src/chat/model-pref.js` (+ test), `ChatWorkspace.jsx` (`<select>` cạnh ô nhập, lưu theo tab, reset khi đổi người dùng, khóa khi đang stream, ẩn nếu ≤1 mục, thẻ nhãn model ở hàng nút của câu trả lời), `chat.css`. Chân trang đổi thành "Chat · Không dùng dữ liệu công ty" (VI/JA) vì "Model nội bộ" sai khi rơi fallback.
- **Kiểm chứng:** `scripts/harness-check.sh full` PASS (backend 1183 passed, frontend 267); mock Playwright 97/97; Dev thật (restart `litellm`+`app`, build `dist`): chọn Hingon → nhãn `Hingon 0.1 Free`, `fallback:false`; chọn vtea (LAN đang tắt) → `81-CuoiVoiDiHoc`, `fallback:true`; chọn `fallback` → nhãn `81-CuoiVoiDiHoc`, `fallback:false`; `model_id` lạ → 422; quét SSE không có chuỗi azure/gpt-5/litellm/alias. E2E thật 9/10 (chỉ lệch ở câu ghi chú "đọc một phần" của file dài — phụ thuộc cách model diễn đạt).
- **Rủi ro còn lại:** nhãn trung tính không báo người dùng rằng lịch sử/tệp có thể đi tới dịch vụ ngoài khi dùng `81-CuoiVoiDiHoc` (quyết định của chủ sở hữu). Chưa commit.

### 2026-12-10 (đêm) — Bỏ qua tìm web khi có tệp đính kèm

- **Quy tắc riêng tư (máy chủ quyết định):** `src/api/chat_stream.py` — nếu yêu cầu có tệp đính kèm (tài liệu hoặc ảnh) thì **không** tìm web dù `web_search=true`: không gọi Tavily, không có sự kiện `sources`, không có kết quả/ghi chú web trong prompt; `meta.web = {"skipped": "attachments"}`. Lý do: câu hỏi về tệp thường chứa nội dung riêng tư (đã thấy câu hỏi về "mật khẩu phòng họp" bị gửi ra ngoài trước đó).
- **Giao diện:** nút Tìm web hiện trạng thái tạm dừng (viền đứt) và ghi chú "Tạm bỏ qua tìm web vì cuộc trò chuyện có tệp đính kèm… Bắt đầu Chat mới để tìm web"; dưới câu trả lời có dòng "Đã bỏ qua tìm web vì có tệp đính kèm". Tệp ở lại cả thread nên cả thread tạm dừng tìm web; Chat mới không tệp thì tìm web lại.
- **Xác minh:** TDD (đỏ trước); `harness-check.sh full` backend **1160**, frontend **262**; Playwright mock **83/83**. Thật trên Dev, đếm log `api.tavily.com`: yêu cầu có tệp → **0 lượt gọi** (meta skipped, không nguồn, vẫn trả lời đúng "ZEBRA-9042"); yêu cầu không tệp → 1 lượt, 4 kết quả, có nguồn.

### 2026-12-10 (tối) — Tavily hoạt động, Chat tạm dùng Azure vì model LAN đã tắt

- **Tavily:** khóa đặt trong `.env.docker` (không commit), `/health.chat.web_search=true`. Thử thật 4 câu (VI/JA, giá vàng, Python 3.13, thời tiết, tin AI): mỗi lượt 4 kết quả web, ~1 giây, có nguồn. Khóa từng dán vào chat nên **cần thu hồi và tạo khóa mới** ở app.tavily.com.
- **Model LAN đã tắt theo yêu cầu** (`vllm-qwen` exited 09:45 UTC; gateway `:8080` liệt kê `vtea-1.2` và `Hingon 0.1 Free` đều `unreachable`) nên Chat báo `CHAT_MODEL_UNAVAILABLE`.
- **TẠM THỜI theo quyết định chủ sở hữu:** `litellm_config.yaml` thêm `general-chat -> azure-chat-fallback` (có chú thích TEMPORARY). **Hệ quả riêng tư: lịch sử Chat và nội dung tệp đính kèm đi tới Azure khi đường dây này còn.** Muốn khôi phục chính sách chỉ-nội-bộ: xóa đúng một dòng đó rồi `docker compose -f docker-compose.dev.yml restart litellm`. Test chính sách đổi thành `test_general_chat_fallback_is_at_most_the_azure_chat_fallback`.
- **Sửa chất lượng:** kết quả web tiếng Nhật làm câu trả lời bị đổi sang tiếng Nhật; thêm quy tắc trong system prompt và `WEB_LANGUAGE_REMINDER` ở cuối tin nhắn (test trước). Đã kiểm tra lại: câu hỏi tiếng Việt trả lời tiếng Việt, có nguồn.
- **Xác minh:** backend chat 137/137 test; end-to-end thật Chat + Tìm web qua Azure, 0 lỗi.
- **IPv4 forwarding (chưa sửa được, cần root):** host đang `ip_forward=1` nhưng **không có cấu hình bền** (`/etc/sysctl.conf` chỉ có dòng comment), Docker vẫn báo "IPv4 forwarding is disabled"; mạng container hiện vẫn thông (container ra được Internet). Lệnh khắc phục dành cho người có sudo: ghi `net.ipv4.ip_forward=1` vào `/etc/sysctl.d/99-docker-ip-forward.conf`, chạy `sysctl --system`, rồi khởi động lại Docker trong giờ thấp điểm (restart làm Docker tính lại cảnh báo; Dev dùng `-dev` nên chỉ ảnh hưởng stack Dev).

### 2026-12-10 — Chat: OCR PDF quét, xuất Word/Excel, tìm web bằng API có khóa (Dev)

- **OCR PDF quét:** `scan_pdf`/`finalize_pdf` trong `src/api/chat_files.py` tách trang có chữ và trang ảnh (<20 ký tự); trang ảnh được OCR bằng bộ OCR của Work (`DocumentParser.ocr_pdf_pages`, ảnh trang là tệp tạm luôn bị xóa) qua `upload_processing_slot` của Work (hàng đợi/GPU dùng chung, quá tải trả 503). Tối đa `CHAT_OCR_MAX_PAGES=30` trang, phần bị cắt được báo `truncated`; thẻ tệp hiện "OCR". Thử thật: PDF quét 2 trang (có tiếng Việt có dấu) ~4 giây, hỏi đáp đúng.
- **Xuất Word/Excel:** `src/api/chat_export.py` + `POST /chat/export` (python-docx/openpyxl; tiêu đề, đoạn, **đậm/nghiêng/code**, danh sách lồng, bảng, khối code, trích dẫn; Excel mỗi bảng một sheet, tiêu đề đậm, đóng băng, bộ lọc, số rõ ràng mới chuyển thành số; ô luôn là chuỗi nên `=HYPERLINK(...)` không thành công thức; không macro, không liên kết ngoài). Nút **Tải Word** dưới mọi câu trả lời, **Tải Excel** chỉ khi có bảng. Bucket rate-limit riêng `chat_export`.
- **Tìm web có khóa:** `chat_web.py` thêm Tavily (`POST api.tavily.com/search`, `Authorization: Bearer`) và Brave (`GET /res/v1/web/search`, `X-Subscription-Token`) theo tài liệu chính thức; mặc định `CHAT_WEB_PROVIDER=tavily`, khóa `CHAT_WEB_API_KEY`. Khóa chỉ nằm trong header, không vào log/URL/body; lỗi 401/429/5xx/timeout/JSON hỏng đều trả rỗng và log mã trạng thái. Chưa có khóa thì `/health.chat.web_search=false` và nút Tìm web **ẩn** (bật `ddgs` bằng `CHAT_WEB_PROVIDER=ddgs`, không khuyến nghị). Bỏ bước viết lại truy vấn bằng model: truy vấn web chỉ là câu hỏi vừa gửi (lịch sử có thể chứa nguyên văn nội dung tệp riêng tư).
- **Xác minh:** TDD; `harness-check.sh full`: backend **1152**, frontend **253**. Playwright mock **76/76**. Đầu-cuối thật trên Dev: chuỗi PDF quét → OCR → model lập bảng → tải Word và Excel, mở lại bằng python-docx/openpyxl thấy đúng dữ liệu (11/11).
- **Tìm web mặc định BẬT (cập nhật cuối ngày):** `frontend/src/chat/web-pref.js` — mỗi tab mặc định bật Tìm web, chỉ lựa chọn **tắt** được nhớ trong tab (`sessionStorage`), đăng nhập người khác đặt lại về bật; ghi chú riêng tư luôn hiện khi đang bật. Chỉ có tác dụng khi máy chủ báo `web_search=true` (có khóa API); chưa có khóa thì nút vẫn ẩn. Playwright mock **80/80**, frontend **261**. Lưu ý: bật mặc định nghĩa là mọi câu hỏi (kể cả hỏi về tệp đính kèm) đều được gửi tới dịch vụ tìm kiếm ngoài và thêm độ trễ một lượt tìm.
- **Chưa kiểm chứng / việc cần làm:** (1) chưa gọi thử Tavily/Brave thật vì chưa có khóa; cần đặt `CHAT_WEB_API_KEY` trong `.env.docker` (không commit) rồi `docker compose -f docker-compose.dev.yml up -d app` (restart không nạp lại env_file). (2) Chưa mở tệp Word/Excel xuất ra bằng Microsoft Office để xem trực quan. Chưa commit; Production chưa đổi.

### 2026-12-10 — Chat: đính kèm tệp (Word/Excel/PDF/PowerPoint), đọc ảnh, tìm web (Dev)

- **Yêu cầu:** làm mục 1, 2, 3 trong danh sách bổ sung giống ChatGPT web: đính kèm tệp, tìm web, đọc ảnh.
- **Backend:** `src/api/chat_files.py` (trích xuất từ bytes bằng PyMuPDF/python-docx/openpyxl/python-pptx, giới hạn kích thước, trang, dòng, pixel và chặn zip-bomb; kho TTL trong bộ nhớ gắn chủ sở hữu, không ghi đĩa/Qdrant; chọn đoạn liên quan bằng embedding BGE-M3 có cache, dự phòng từ vựng), `src/api/chat_web.py` (ddgs, thử lại đổi vùng), `src/api/chat_stream.py` (thêm `POST /chat/attachments`, `DELETE /chat/attachments/{id}`, `attachment_ids`/`web_search` trong `/chat/stream`, sự kiện `sources`, `meta.attachments`/`meta.web`). Mỗi tính năng có công tắc riêng (`CHAT_FILES_ENABLED`, `CHAT_WEB_SEARCH_ENABLED`, `CHAT_VISION_ENABLED`) và `/health.chat` báo đủ khả năng. Nội dung tệp/kết quả web luôn nằm ở tin nhắn người dùng như dữ liệu không tin cậy, không vào system prompt. Truy vấn web chỉ là câu hỏi người dùng vừa gửi (không dùng nội dung tệp hay lịch sử). Excel ghi sẵn số dòng/cột vì model đếm sai (40 dòng → 38 trước khi sửa).
- **Frontend:** `chat/chat-files.js` + `ChatWorkspace.jsx`: nút đính kèm, kéo thả, dán ảnh, chip trạng thái, tối đa 5 tệp, tệp ở lại trong cả hội thoại, nút **Tìm web** có ghi chú riêng tư, danh sách nguồn, ghi chú "đã đọc X/Y đoạn" và "không tìm được kết quả web", xử lý tệp hết hạn. Đăng xuất/đổi người dùng/xóa hội thoại gọi DELETE dọn bản sao trên máy chủ và đặt lại Tìm web.
- **Xác minh:** TDD; `scripts/harness-check.sh full`: backend **1093**, frontend **248**. Playwright mock **67/67**. Đầu-cuối thật trên Dev (trình duyệt + model thật, tệp tổng hợp): Word, Excel, PowerPoint, PDF, PNG, tệp 246 nghìn ký tự (rút 9/298 đoạn, tìm đúng chi tiết ẩn) và câu hỏi tiếp theo đều đúng, **10/10**. `vtea-1.2` đọc được ảnh (`MEIBOOK 4821`).
- **Giới hạn đã biết:** tìm web **không đáng tin** từ máy này — các công cụ tìm kiếm trả 403/429/trang chống bot (DuckDuckGo 202, Brave 429, Google 403) nên thường trả 0 kết quả; Chat khi đó nói rõ chưa kiểm chứng được. Muốn ổn định cần API tìm kiếm có khóa hoặc SearXNG tự host. PDF dạng ảnh quét chưa hỗ trợ; model chỉ nhận ~9.000 ký tự ngữ cảnh tệp nên bảng/tệp rất dài chỉ đọc phần liên quan (không tổng hợp toàn bảng). Chưa commit; Production chưa đổi.

### 2026-12-10 — Tách Chat phổ thông và Work (toàn bộ module) trên Dev

- **Yêu cầu:** biến toàn bộ module hiện có thành chế độ **Work** (không phải "Cowork") và thêm **Chat phổ thông** dùng model vLLM hiện hành. Người dùng chọn: Chat cho nhân viên và khách; lịch sử Chat chỉ trong tab.
- **Backend (mới, cô lập với Work):** `src/api/chat_stream.py` — `POST /chat/stream`, schema `extra="forbid"` (không `mode`/`tools`/`system`), cổng nhân viên/khách qua `verify_mkac_employee`, rate-limit bucket riêng `chat`, giới hạn song song, từ chối câu đòi lộ prompt mà không gọi model (`prompt_guard`), lịch sử client bọc như dữ liệu không tin cậy. Gọi alias LiteLLM mới `general-chat` (`litellm_config.yaml`) với `max_retries=0`, không tools/RAG/DB/cache; alias **không có fallback Azure** (vLLM lỗi thì Chat báo lỗi chung chung, không lộ chi tiết upstream). Stream token trực tiếp (không qua `guarded_sse` vì buffer và chặn code/SQL), loại `<think>` an toàn qua ranh giới chunk. `CHAT_ENABLED` mặc định tắt; chỉ `docker-compose.dev.yml` bật. `/health` thêm `chat.enabled`.
- **Frontend:** `surface.js`, `chat/{chat-store,chat-stream}.js`, `chat/ChatWorkspace.jsx`, `chat/chat.css`; `main.jsx` bọc render: Chat mặc định khi `chat.enabled`, Work giữ mounted nhưng ẩn (không mất hội thoại MSM/MMS/5M1E/Abnormal), công tắc **Chat | Work** ở cả hai header, danh sách module Work trong sidebar Chat, logout xóa lịch sử Chat. Sidebar kiểu ChatGPT: Chat mới, tìm (Ctrl K), nhóm Hôm nay/7 ngày/30 ngày, đổi tên/xóa, thu gọn rail, drawer trên mobile; composer tự giãn, Enter gửi (an toàn IME), Dừng, Tạo lại, Sao chép, cuộn bám đáy. `/qa-survey*` vẫn đi trước shell.
- **Xác minh:** TDD (đỏ trước) — `tests/test_chat_stream.py` 18, thêm test alias không fallback; backend `scripts/harness-check.sh full` **1033/1033**, frontend **233/233**, pyflakes/JSON/whitespace/Compose đạt. Playwright mock không proxy **31/31** (mặc định Chat, đăng nhập, stream + bảng/code, F5 giữ lịch sử, tìm/đổi tên/tạo lại, Dừng, 429, Chat↔Work giữ state, logout xóa lịch sử, phone drawer, sáng/tối, tắt Chat, /qa-survey). Dev: preflight đúng (`meibook-dev`, `-dev`, 4001/8002, bind `frontend/dist`); restart `litellm`, `up -d app`; `/health` 200 có `chat.enabled=true`; smoke câu hỏi thật bằng mã khách nhận `status→meta→token…→done` từ `vtea-1.2`, câu đòi lộ prompt bị từ chối, mã sai 403, field lạ 422; build vào `dist`, cổng 8002 phục vụ `index-ZPvej_V3.js` (có `/chat/stream`), `/qa-survey` 200.
- **Rủi ro còn lại:** chưa kiểm tra fallback bằng cách chủ động làm hỏng upstream (chỉ có test cấu hình + test client giả); mã nhân viên chỉ là cổng truy cập; rate limit trong bộ nhớ theo IP; bootstrap Work vẫn tạo session khi mở trang. Chưa commit, Production chưa đổi (`CHAT_ENABLED` mặc định tắt).

### 2026-12-10 — Sửa 3 lỗi regex MES/WMS + prompt Research tiếng Nhật và benchmark lại `vtea-1.2` (Dev)

- **MES ([src/integrations/mes_database.py](src/integrations/mes_database.py)):** thêm `_has_additional_count_filter` để các câu đếm Lot/bản ghi lỗi có điều kiện lọc (`status`, thời gian, so sánh, nhóm) hoặc hỏi thêm tổng số lượng lỗi nhường về `mes_sql_agent` thay vì bị deterministic counter chặn sớm.
- **WMS ([src/integrations/mes_wms_database.py](src/integrations/mes_wms_database.py)):** thêm biên định danh cho `PROCESS_LABEL` / `ITEM_LOT_LABEL` / `TRANSACTION_LABEL` và loại bỏ token bắt đầu bằng `_`/`-` trong `_extract_code_after`, tránh tách nhầm `process_id` thành `_id`.
- **Research tiếng Nhật ([src/rag/prompts.py](src/rag/prompts.py), [src/rag/rag_pipeline.py](src/rag/rag_pipeline.py)):** thêm `RESEARCH_SYSTEM_PROMPT_JA` và khung prompt/chỉ thị tiếng Nhật khi câu hỏi Research là tiếng Nhật; sửa lỗi regex raw-string trong `_is_japanese_text` và trả câu không tìm thấy thông tin bằng tiếng Nhật (`RESEARCH_NO_INFORMATION_ANSWER_JA`).
- **Xác minh:** thêm 9 test mới (đỏ trước sửa, xanh sau sửa) trong `tests/test_mes_database.py`, `tests/test_mes_wms_database.py`, `tests/test_rag_no_information.py`; bộ test liên quan đạt **239/239**, `scripts/harness-check.sh quick` đạt. Benchmark 40 câu cô lập (`fallbacks: []`) với `vtea-1.2` trên Dev tăng từ **35/40 (87,5%)** lên **40/40 (100,0%)**, median `1,49 s`, p95 `4,84 s`, `0` lỗi / `0` drift / `0` meta-leak; đã khôi phục stack Dev về `docker-compose.dev.yml` chuẩn. Chưa commit.

### 2026-12-10 — Chuyển API LLM chính sang `vtea-1.2` cho cả Dev và Production

- Thêm `scripts/switch-llm-upstream.sh` (hỗ trợ kiểm tra target/endpoint, sao lưu env, cập nhật 4 biến `REMOTE_LLM_*`, recreate riêng LiteLLM, `--smoke-only` gửi `LITELLM_MASTER_KEY` qua stdin và `--rollback`).
- Đã chạy cho cả Dev (`meibook-litellm-dev`, cổng `4001`) và Production (`meibook-litellm`, cổng `4002`): kiểm tra `/v1/models` trả `vtea-1.2` và `Hingon 0.1 Free`; recreate riêng LiteLLM; gọi thử `auto-model` với `fallbacks: []` đều trả HTTP 200 (`OK`) đúng upstream mới; `/health` web trên cả hai máy trả 200.

### 2026-12-10 — Smoke test và triển khai QA Survey / MMS preview

- Dev: build frontend và restart riêng app; `/health`, `/qa-survey`, `/qa-survey/results`, `/api/surveys/qa/meta` trả 200; results API trả 503 khi chưa cấu hình admin, không gửi phiếu.
- Production: fast-forward main tới `3b9d62c`, frontend test 212/212 và build đạt, restart riêng app; health, trang survey, metadata và bundle trả 200; results API trả 503 khi chưa cấu hình admin. Chưa kiểm tra trình duyệt hay luồng gửi phiếu end-to-end.

### 2026-12-10 — Khắc phục lỗi test trước phát hành

- Harness full ban đầu: frontend 212/212; backend 999 đạt, 6 lỗi. Bốn test async thiếu `pytest-asyncio`; hai test 503 phụ thuộc verifier toàn cục sau khi import API chính.
- Khai báo `pytest-asyncio` trong dependency host và cài vào môi trường Dev; cô lập verifier bằng monkeypatch trong hai test, không thay đổi xác thực runtime.
- Kiểm tra tái hiện theo thứ tự cùng bốn test async: 8/8 đạt. Harness full chạy lại thành công: backend 1005/1005, frontend 212/212; whitespace, pyflakes, JSON và Compose Dev đều đạt.

### 2026-12-10 — Thêm khung giao diện cho chế độ hỏi đáp MMS (frontend, Dev)

- **Yêu cầu:** thêm giao diện cho module mới **MMS** (khác MSM), chỉ làm khung UI + mock endpoint, chưa đụng backend.
- **Thêm mới:**
  - `frontend/src/mms-mode.js`: `MMS_ENDPOINTS` (`/mms/query/stream`, `/mms/query/stop`), `buildMmsPayload`, `canSubmitMmsQuestion`, `reduceMmsEvent`, `resolveMmsPresence`, `formatMmsErrorMessage` (dịch 404/501/503/MMS_NOT_CONFIGURED sang thông báo VI/JA rõ ràng thay vì `Not Found`), `streamMmsQuery`, `stopMmsQuery`.
  - `frontend/src/components/MmsMode.jsx`: màn hình chào + robot + 4 thẻ tác vụ mẫu VI/JA (Bảo trì tuần này, Sự cố đang mở, Lịch định kỳ, Lịch sử sửa chữa) có bước preview câu hỏi trước khi gửi; banner báo đang chờ kết nối API khi `/health` chưa trả `mms.available=true`; luồng stream SSE, markdown table, gợi ý tiếp theo, nút Dừng, và trạng thái đồng bộ với `RoamingRobot`.
  - `frontend/test/mms-mode.test.js`: 7 unit test (đỏ trước khi viết module).
- **Cập nhật:** `frontend/src/mode-tabs.js` (thêm `mms` vào `EMPLOYEE_PROTECTED_MODES` và `visibleModeKeys`), `frontend/src/task-launcher.js` (nhãn ngắn + icon VI/JA cho 4 thẻ MMS), `frontend/src/components/TaskLauncher.jsx` (`MODE_ICONS.mms`), `frontend/src/main.jsx` (đăng ký mode `mms`, icon `Wrench`, state `mmsStatus`/`mmsTurnCount`/streaming, clear/switch/logout guard, nhánh render `MmsMode`), `frontend/test/mode-tabs.test.js`, `frontend/test/abnormal-mode.test.js`.
- **Xác minh:** `npm --prefix frontend test` **212/212** pass; Playwright mock không proxy (`/tmp/ui-bench/mms-check.mjs`) **13/13** pass (desktop sáng chưa có backend → banner + preview không gửi + 404 hiện thông báo rõ; desktop tối mock SSE → bảng markdown + pills; phone sáng không tràn ngang, 0 pageerror); `git diff --check` sạch; build vào `frontend/dist` Dev, cổng `8002` phục vụ đúng bundle mới (`index-CYdM8thM.js`, `index-Dg_haznZ.css`) và `/health` trả `200`. Không sửa backend, không restart container, chưa commit.

### 2026-12-10 — Kéo QA Survey về Dev và dọn `VLLM-PD-dev` trên server Production

- **Kéo code về `/home/jkl/Code/VLLM-PD`:** chép 8 file mới và gộp chỉnh sửa 8 file còn lại của `survey.qa_needs` từ `/home/mkacai/Code/VLLM-PD-dev` trên `mkacai-prod`, giữ nguyên các thay đổi MMS mode và `scroll-follow` đang có trên Dev.
- **Dọn `mkacai-prod`:** chạy `docker compose -f docker-compose.dev.yml down` (không `-v`), `git worktree remove --force /home/mkacai/Code/VLLM-PD-dev`, `git worktree prune`, `git branch -D dev` và xóa các file thuộc `mkacai`; stack Production `vllm-pd` (`:8001`) tiếp tục healthy, giải phóng ~1,64 GiB VRAM + ~2,8 GiB RAM. Còn lại 86 MB `qdrant_storage/` thuộc `root` cần `sudo rm -rf` trên `mkacai-prod`.

### 2026-12-08 — So sánh hiệu năng Meibook vs Open WebUI + tối ưu layout Meibook (frontend, Dev)

- **Báo cáo so sánh:** ghi vào `Markdowns/Compare_UI.md` (số đo 1× CPU và 6× CPU throttle GPU/SwiftShader trên cùng luồng
  158 mảnh × 30 ms, phân tích nguyên nhân, kết quả trước/sau tối ưu và 8 mẫu thiết kế quen thuộc kiểu ChatGPT).
- **Tối ưu layout Meibook:**
  - Chuyển hoạt ảnh `robot-hover` từ `<g class="robot-floating">` trong SVG sang `.agent-robot` (HTML, `will-change: transform`)
    để Chromium composite trên GPU (idle layouts giảm **180 → 15**, `layoutMs` **4 → 0 ms**; máy yếu SW **22,5 → 0 ms**).
  - Đổi `@keyframes presence-eq` (`styles.css`) và `@keyframes waiting-bar` (`intro.css`) từ `height` sang `transform: scaleY`.
  - Tạm dừng `MutationObserver` subtree của `RoamingRobot` khi đang `answering` (`frontend/src/scroll-follow.js`).
  - Cuộn bám đáy thông minh kiểu ChatGPT (`scroll-follow.js`, `main.jsx`): dùng `behavior: "auto"` lúc stream, dừng kéo khi người
    dùng cuộn lên đọc, hiện nút nổi `.scroll-to-bottom-btn`; thêm `content-visibility: auto` cho `.message`.
- **Kết quả đo sau tối ưu (stream 158 mảnh):** số lần layout giảm **475 → 251** (-47%), `layoutMs` **98 → 44 ms** (-55%),
  `scriptMs` **236 → 182 ms** (-23%); dưới 6× CPU throttle: `layoutMs` **360 → 201 ms** (GPU) và **456 → 257 ms** (SW),
  đều thấp hơn Open WebUI (331–338 ms, 297–299 layouts).
- **Xác minh:** `npm --prefix frontend test` **199/199** pass (4 test mới trong `test/scroll-follow.test.js` đỏ trước khi viết module);
  Playwright kiểm tra cuộn bám đáy + nút cuộn xuống 10/10 (desktop + phone, 0 lỗi, 0 tràn ngang); `git diff --check` sạch;
  build vào `frontend/dist` Dev, cổng 8002 khớp asset, `/health` 200. Không restart, không commit.

### 2026-12-08 — Thử Open WebUI làm giao diện cho Meibook (Dev, không sửa code Meibook)

- **Kiến trúc:** Open WebUI v0.14.0 làm UI; Meibook giữ nguyên logic. Một Pipe Function
  (`integrations/openwebui/meibook_pipe.py`) gọi `POST /query/stream` và map SSE `token`/`status`/`sources`/
  `replace`/`error` sang sự kiện Open WebUI. Mỗi mode là một model (`meibook.mkac|mes|wms|cctvai|qa`) +
  mỗi chủ đề Research sẵn sàng (`meibook.research__<topic>`). Mã nhân viên/ngôn ngữ là User Valves. Tác vụ
  nền (title/tags) bị chặn ở pipe và tắt bằng env để không tốn rate-limit per-IP của Meibook.
- **File mới:** `integrations/openwebui/{meibook_pipe.py,docker-compose.openwebui.yml,README.md}`,
  `tests/test_openwebui_pipe.py`. Không sửa file Meibook hiện có.
- **Runtime:** container `meibook-openwebui-dev` (project `meibook-openwebui-dev`, volume
  `meibook-openwebui-dev-data`) ở `0.0.0.0:3000` theo yêu cầu (mở LAN), nối mạng `meibook-dev_default`.
  Đăng ký mới mặc định `pending`; admin trial lưu ở `~/.config/meibook-openwebui/admin.env` (600, ngoài Git).
  Gợi ý mặc định thay bằng 4 câu Meibook.
- **Xác minh:** `tests/test_openwebui_pipe.py` 11/11 (offline, mock HTTP); pyflakes sạch; compose `config -q`.
  Live qua `/api/chat/completions` của Open WebUI → Meibook: MKAC 200 (~11 s), MES 200 (~2 s), Research
  CNTT 200 (~11 s), WMS 200 (~2 s); QA với guest bị Meibook trả 403 và hiển thị lỗi rõ (đúng thiết kế).
  Log Meibook `query_complete error=False` cho cả 4. Playwright: đăng nhập, chọn model MES, gửi câu → câu trả lời
  hiển thị. LAN `http://<ip>:3000` HTTP 200.
- **Nghiên cứu giấy phép UI chat (GitHub API, 2026-12-08):** MIT — LibreChat, assistant-ui, AnythingLLM, NextChat,
  Big-AGI; Apache-2.0 — HF chat-ui, Vercel chatbot, Jan; AGPL — Cherry Studio, textgen; giấy phép riêng có giới hạn
  thương hiệu/thương mại — Open WebUI (cấm gỡ branding > 50 user/30 ngày), Dify, LobeHub.
- **Còn lại / rủi ro:** chưa liên kết tài khoản Open WebUI với danh bạ nhân viên; mọi request chung một IP container
  (rate-limit 15/phút chia sẻ); Research upload, preview trang, artifact báo cáo chưa có qua Open WebUI; ổ đĩa còn
  ~18 GB (image 5,75 GB). Chưa commit.

### 2026-12-02 — Lõi cầu thần kinh 3D WebGL2 & giao diện sống theo sự kiện thật (frontend, Dev)

- **Nghiên cứu bổ sung (ghi tại `Markdowns/AI_INTERFACE_MOTION.md`):** đối chiếu benchmark WebGL2 shader thuần vs. OGL/Three.js/R3F (void 2026, Alan Basilio Neural Field, Originkit/shadcn WebGL Orb) và nghiên cứu HCI về micro-waits / AG-UI event telemetry (Pu et al., arXiv:2610.27170; AgentSurface; Kanopy Labs).
- **Triển khai trong Dev (0 dependency npm mới, 100% offline/LAN):**
  - `frontend/src/neural-core.js` + `frontend/src/components/NeuralCore.jsx`: mặt cầu thủy tinh/plasma thần kinh 3D giải tích + 2 vành quỹ đạo 3D có che khuất độ sâu thật bằng WebGL2 GLSL ES 3.00 (1 fullscreen triangle, 1 draw call, `DPR ≤ 1.5`, khởi tạo sau first paint, tự `cancelAnimationFrame` khi ẩn tab/ra khỏi viewport/`reduced-motion`/tắt motion, giải phóng `WEBGL_lose_context` khi unmount, tự hạ xuống CSS 3D khi thiếu WebGL2).
  - `frontend/src/intro.js` + `IntroSplash.jsx` + `AgentPresence.jsx`: kịch bản 2 hồi cho 8 giây đầu — Hồi 1 (`0–2,6s` + `0,6s` bay bàn giao) tích hợp lõi 3D và nghiêng parallax theo con trỏ (`introStageTilt` giới hạn `±8°`); Hồi 2 (`2,6–8s+`) robot đáp vào bệ quỹ đạo 3D sống (`neural-core-dock`) trên màn hình chào của mọi chế độ (`mkac`, `mes`, `wms`, `cctvai`, `qa`, `research`, `msm`, `fivem1e`, `abnormal`).
  - `frontend/src/live-telemetry.js` + `AgentPresence.jsx` + `MessageList.jsx` + `ChatInput.jsx` + `main.jsx` + `agent-presence.js`: thêm `LivePresencePill` và dải năng lượng `.workspace-header::after` phản ánh trạng thái thật mỗi giây; giữ lại dấu vết các bước SSE `status` thật đã hoàn thành (`.waiting-steps`); sửa `resolveAgentPresence` để chuyển đúng sang `answering` ngay khi nhận token đầu tiên; hiển thị chip đang tạo câu trả lời + huy hiệu thời gian xử lý thực đo (`.message-duration`) khi xong; hoãn gợi ý tiếp theo tới khi stream kết thúc; thêm hào quang gõ phím theo độ dài nháp (`--typing-energy`).
- **Xác minh:** TDD đỏ→xanh cho `neural-core.test.js`, `live-telemetry.test.js`, `intro.test.js`, `agent-presence.test.js` (`195/195` pass); Playwright headless đa vòng đạt tuyệt đối (0 `pageerror`/`console.error`, 0 tràn ngang kể cả `320×568` và `844×390`); kiểm tra trực quan ảnh chụp sáng/tối, Việt/Nhật. Chưa commit theo quy tắc repo.

### 2026-11-25 — Đối chiếu nguồn gốc công nghệ giao diện AI & hoàn thiện trạng thái chờ trung thực (frontend, Dev)

- **Research nguồn gốc:** ghi tại `Markdowns/AI_INTERFACE_MOTION.md` (không chạm Production, không gửi thông tin dự án ra ngoài).
  - Ấn tượng thị giác hình thành trong ~50 ms (Lindgaard 2006); NN/g ghi nhận 10 s đầu quyết định và ngưỡng phản hồi 0,1 / 1 / 10 s; con số "8 giây / cá vàng" là myth không nguồn.
  - Giữ **CSS 3D/SVG + View Transitions API** (0 KB dependency mới, chạy offline trong LAN; Three.js/R3F ~131–269 KB thứ cấp, Rive tối thiểu ~222 KB nén, Spline self-hosted đòi Enterprise). Học cấu trúc pattern của shadcn AI Elements (Reasoning, Tool, Sources, Confirmation) cho sự kiện thật thay vì cài Tailwind/shadcn.
  - Chuẩn tiếp cận: WCAG 2.2.2 (chuyển động > 5 s cần tạm dừng) và 2.3.3, cùng `prefers-reduced-motion`.
- **Thay đổi trong Dev (không động Production, giữ nguyên sửa dở ở `main.jsx` và `fivem1e-mode.test.js`):**
  - `frontend/src/intro.js`: thêm `waitingCopy({ status, elapsedMs, language })` và `LONG_WAIT_MS = 10_000`. Khi chưa có sự kiện SSE `status` từ backend, hiển thị câu trung lập ("Đang xử lý yêu cầu..." / 「リクエストを処理しています...」) thay vì xoay vòng câu giả ("đang đối chiếu nguồn...", "sắp có kết quả..."); từ giây thứ 10 hiện gợi ý trỏ nút Dừng/停止.
  - `frontend/src/components/MessageList.jsx`: thay cặp xoay vòng `text.waiting[waitingMessageIndex]` bằng `<WaitingHead>` dùng `useElapsed()`, `waitingCopy`, đồng hồ thời gian thực `aria-hidden` và `.waiting-hint`.
  - `frontend/src/intro.css`: thêm style `.waiting-hint` (sáng/tối).
  - `frontend/test/intro.test.js`: thêm 2 test cho `waitingCopy` (đỏ trước khi sửa, xanh sau).
- **Xác minh (Dev, không commit):**
  - `npm --prefix frontend test`: **135/135** pass (baseline 133 + 2 test mới).
  - `npm --prefix frontend run build`: build thành công (`index-CHUXit_c.js` 482.65 kB / 148.35 kB gzip, `index-DatyOEAi.css`); cổng Dev `8002` đang phục vụ đúng asset mới và `/health` trả `healthy`.
  - Playwright mock trên dist Dev (không gọi model/backend thật): `live-check.mjs` **540/540** qua 3 vòng liên tiếp (6 cỡ màn hình × sáng/tối × VI/JA, auto-dismiss, replay khi reload, `?intro=0`, `reduced-motion`, bỏ qua bằng Enter/Escape/click/wheel, đồng hồ thật, gợi ý sau 10 s, status SSE thật, phone 360×740 không tràn ngang); bộ cũ với `?intro=0`: `roam-check` 27/27, `motion-check` 18/18, `interact` 30/30, `focus-check` 10/10. Ảnh chụp tại `/tmp/meibook-ui-audit/live/`.
- **Còn lại:** 2 file sửa dở từ trước trong Dev (`frontend/src/main.jsx`, `frontend/test/fivem1e-mode.test.js`) vẫn giữ nguyên; `MsmMode.jsx` / `Fivem1eMode.jsx` dùng khung chat riêng nên chưa có `WaitingHead`/đồng hồ chờ của `MessageList.jsx`; `waitingMessageIndex` props ở `main.jsx`/`MessageList.jsx` vẫn giữ để không đụng `main.jsx`.

### 2026-11-18 — Intro robot chạy mỗi lần tải trang (frontend, Dev)

- **Yêu cầu:** hiệu ứng khởi đầu chỉ thấy 1 lần/ngày (lưu `meibook-intro-seen` = ngày trong localStorage); người dùng muốn lần nào vào/reload cũng thấy.
- **Sửa:** `src/intro.js` bỏ `INTRO_STORAGE_KEY`, `markIntroSeen`, logic theo ngày; `shouldPlayIntro({ search })` trả `true` trừ khi
  URL có `?intro=0` (tắt cho 1 lần tải: kiosk/demo/test). `IntroSplash.jsx` không đọc/ghi storage nữa. Giữ nguyên: bỏ qua được bằng
  phím/chuột/chạm/cuộn, không chặn app, reduced-motion dùng bản ngắn ≤ 0,6 s, bản đầy đủ 2,6 s. Cờ cũ còn trong trình duyệt bị bỏ qua.
- **Test:** `test/intro.test.js` viết lại 3 test hành vi (mỗi lần tải, không phụ thuộc storage, `?intro=0`) — 2 đỏ trước khi sửa.
  `npm --prefix frontend test` 92/92. Playwright mock 15/15 (lần đầu + reload ×2 đều hiện và tự kết thúc, không lưu gì, cờ cũ không
  chặn, phím tắt < 1 s, `?intro=0` tắt rồi lần sau hiện lại, reduced-motion hiện lại khi reload). Bộ cũ chuyển sang `?intro=0`:
  robot 27/27, tương tác 30/30, motion 18/18, focus 10/10, theme 10/10, composer 20/20. Build Dev; bundle 8002 khớp, không còn
  `meibook-intro-seen`; `/health` 200. Không commit.

### 2026-11-18 — Nút đính kèm đè chữ trong ô nhập Research (frontend, Dev)

- **Lỗi:** ở Research/upload, `.composer-attach` (nút ghim giấy) đè lên chữ placeholder. Đo trong trình duyệt: nút rộng 44 px
  (kích thước `.icon-button` chung) đặt ở `left: 9px` → kết thúc x=506, trong khi chữ bắt đầu ở x=501 (`padding-left: 48px` cố định) →
  chồng 5 px. Trên phone nút 48 px / chữ cách 4 px.
- **Sửa:** ba biến `--attach-size/--attach-inset/--attach-gap` trên `.composer:has(.composer-attach)`; nút và `padding-left` của
  textarea cùng tính từ ba biến này (36 px desktop, 44 px phone), selector `.composer .composer-attach` đủ mạnh để thắng
  `.icon-button` (và override trong media query). Bỏ hai giá trị cứng `48px`/`58px` đã lệch nhau.
- **Xác minh:** Playwright mock, không proxy, Research + upload (1 file giả): 20/20 (VI sáng desktop, JA tối desktop, phone, tablet:
  không chồng, khoảng cách ≥ 8 px, không tràn, không lỗi); các bộ cũ robot 27/27, tương tác 30/30, motion 18/18, focus 10/10,
  theme 10/10; `npm --prefix frontend test` 92/92. Build Dev; asset 8002 khớp; `/health` 200. Không commit.

### 2026-11-18 — Theme "Meiko Light" cho môi trường nhà máy (frontend, Dev)

- **Quyết định người dùng:** màu chủ đạo xanh Meiko + vàng an toàn; mặc định nền sáng.
- **Màu:** token `--aurora-*` (giữ tên để không phải đổi rule phụ thuộc, kể cả `intro.css`) chuyển sang xanh công nghiệp
  `#0284c7/#0369a1/#075985`, vàng `#f59e0b` chỉ cho điểm nhấn nhỏ (icon chip thứ 2 với chữ `#451a03` 7:1, vạch dưới nhãn khi hover,
  con trỏ stream, vạch quét). Nền `#f7f9fc`, chữ slate `#0f172a`. ~170 chỗ indigo/violet còn lại trong `styles.css` + `intro.css`
  đổi sang thang xanh tương ứng; giữ màu ngữ nghĩa (WMS xanh lá, lỗi đỏ, accent topic tím/OpenAI dot). Tương phản: nút chữ trắng
  ≥ 5.9:1, ink 7.2:1, muted 4.5:1+. Bản trước: `/tmp/meibook-ui-audit/{styles,intro}.before-meiko-light.css`.
- **Mặc định nền sáng:** `src/theme-preference.js` + `test/theme-preference.test.js` (3 test, đỏ trước khi có module).
  `"system"` cũ được lưu ngầm → chuyển sang `light` **một lần** (cờ `meibook-theme-light-default`); lựa chọn sáng/tối/hệ thống
  sau đó được tôn trọng. Script inline trong `index.html` khớp cùng logic để không nháy nền tối; theme-color mới.
- **Phiên khác:** working tree có `IntroSplash.jsx`, `intro.css`, `intro.js`, `test/intro.test.js` (không do phiên này tạo, chỉ đổi
  màu trong `intro.css`). Script Playwright được cập nhật để đánh dấu intro đã xem trước khi kiểm thử.
- **Xác minh:** `npm --prefix frontend test` 92/92. Playwright mock, không proxy: theme 10/10 (OS tối → sáng; "system" cũ → sáng một
  lần; tối chủ động giữ; "system" sau migrate tôn trọng; nút trắng trên xanh; không còn indigo/violet trong style render; phone không
  tràn), robot 27/27, tương tác 30/30, motion 18/18, focus 10/10. Build Dev; asset 8002 khớp; `/health` 200. Không commit.

### 2026-11-18 — Intro "thức dậy" 3D lần mở đầu + đồng hồ chờ thật (frontend, Dev)

- **Research:** `/tmp/meibook-ui-research/research.md` (nguồn NN/g, web.dev, MDN…). "Quy tắc 8 giây / cá vàng" là số liệu
  không có nguồn; điều có thật là ấn tượng đầu ~50 ms và mốc NN/g 0,1 s / 1 s / 10 s. Three.js/R3F/Spline/Rive tốn 130–500+ KB
  gzip cho vài giây hiệu ứng nên không dùng; chọn CSS 3D transform + SVG robot sẵn có (0 KB thư viện, chạy offline).
- **Thêm:** `frontend/src/intro.js` (+ `test/intro.test.js`, 6 test; mutation kiểm tra test đỏ khi bỏ logic once-per-day):
  phát 1 lần/ngày (localStorage `meibook-intro-seen`; storage lỗi → bỏ qua), biến thể `full`/`lite`/`reduced` theo
  reduced-motion, save-data, CPU ≤ 2 nhân; `?intro=1` để demo; `formatElapsed`. `components/IntroSplash.jsx` + `intro.css`:
  overlay `aria-hidden`, nền aurora xoay, 3 vòng quỹ đạo 3D + 18 hạt hội tụ, robot "thức dậy" (mắt mở), chữ MEIBOOK; dòng
  trạng thái đổi sang "Sẵn sàng" chỉ khi `/health` thật trả về; tự tắt ~2,6 s, bấm phím/chạm/cuộn để bỏ qua. App render và
  dùng được ngay bên dưới (không chặn). Reduced motion: tĩnh, 0,6 s.
- **"Sống mỗi giây", trung thực:** `MessageList` thêm đồng hồ đếm thời gian chờ thật (giây/秒) trong bóng chờ, `aria-hidden`
  để không làm phiền trình đọc màn hình; biến mất khi câu trả lời về.
- **`main.jsx`:** chỉ thêm import + 1 dòng `<IntroSplash>` (tránh đụng thay đổi dở của phiên khác).
- **Xác minh:** `npm --prefix frontend test` 85/85. Playwright mock, không proxy (`/tmp/meibook-ui-audit/intro-check.mjs`):
  21/21 (hiện lần đầu, 3D rings/hạt, aria-hidden, app render bên dưới, "sẵn sàng" sau /health, tự tắt, cùng ngày không hiện
  lại, bỏ qua bằng phím/chuột, phone không tràn, reduced-motion, `?intro=1`, đồng hồ đếm thật, không lỗi). Ảnh sáng/tối/phone
  ở `/tmp/meibook-ui-audit/intro/`. Build Dev (JS +~1,4 KB gzip); asset 8002 khớp; `/health` 200. Không commit.
- **Chưa làm (đề xuất):** nhãn giai đoạn thật từ backend qua SSE ("Đang tìm tài liệu", "Đang viết"), timeline từng bước
  có thời lượng, nút Hủy rõ khi chờ > 10 s.
- **Hoàn thiện (cùng ngày):** thêm sàn lưới phối cảnh 3D trôi về phía người xem; vòng quỹ đạo vẽ bằng mask trong suốt
  thật; dòng trạng thái + thanh tiến độ theo `/health` thật (đang kết nối → shimmer, online → đầy, offline → đỏ "Chưa kết
  nối được máy chủ", không bao giờ báo "sẵn sàng" giả); khi thoát, robot intro bay vào đúng vị trí robot thật
  (`handoffTransform`, 3 test). Sửa lỗi thật: `runViewTransition` để rơi promise bị từ chối "Transition was skipped" thành
  `pageerror` khi transition bị bỏ qua (test đỏ trước, xanh sau).
- **Kiểm thử lặp:** `npm --prefix frontend test` 89/89. Ma trận Playwright mock `/tmp/meibook-ui-audit/intro-matrix.mjs`
  (6 cỡ màn hình × sáng/tối × VI/JA, 3 trạng thái server, 6 cách bỏ qua, biến thể full/lite/reduced, reload nhanh,
  dùng app sau khi bỏ qua) chạy 1 + 3 + 2 vòng: 289 → 867/867 → 578/578, không lỗi. Bộ cũ khi intro đã xem: robot 27/27,
  motion 18/18, tương tác 30/30, focus 10/10. Build Dev; asset 8002 khớp; `/health` 200. Không commit.

### 2026-11-18 — Theme "Aurora": màu chủ đạo indigo→violet→cyan + font hiện đại (frontend, Dev)

- **Màu:** remap toàn bộ teal thương hiệu (~130 chỗ: hex + rgba) sang thang indigo/violet trong `styles.css`; giữ nguyên màu ngữ
  nghĩa (WMS ready xanh lá, lỗi đỏ, cảnh báo vàng). Bản trước khi đổi: `/tmp/meibook-ui-audit/styles.before-aurora.css`.
- **Lớp "Aurora" cuối `styles.css`:** token `--aurora-*`, nền body gradient mờ, header kính mờ + đường kẻ gradient, tiêu đề chữ
  gradient, thẻ tác vụ viền gradient khi hover + icon chip gradient (3 tổ hợp luân phiên), preview và ô nhập viền gradient khi
  focus, nút chính gradient, bóng thoại người dùng gradient nhạt, avatar trợ lý gradient. Sáng/tối, reduced-motion, forced-colors.
- **Font:** Merriweather (serif) → Be Vietnam Pro (VI) + Noto Sans JP (JA) qua Google Fonts trong `index.html`; theme-color mới.
- **Tương phản:** gradient sau chữ trắng chỉ dùng điểm dừng ≥ 4.5:1 (#4f46e5 6.3, #7c3aed 5.7, #0e7490 5.4, #be185d 6.0);
  chữ tiêu đề gradient sáng/tối, link/ink 7.4–9.5. Sửa specificity tiêu đề (rule `.empty-copy h1` cũ thắng).
- **Xác minh:** `npm --prefix frontend test` 79/79; Playwright mock không proxy: robot/bóng thoại 27/27, tương tác 30/30,
  motion 18/18, focus 10/10; ảnh sáng/tối/phone không tràn, không lỗi. Build Dev; asset 8002 khớp; `/health` 200. Không commit.
- **Lưu ý:** font tải từ Google Fonts (máy offline/chặn mạng sẽ dùng system-ui). Logo MEIKO giữ nguyên màu thương hiệu riêng.

### 2026-11-18 — Viền focus thừa trong ô chọn chế độ (frontend, Dev)

- **Nguyên nhân:** rule toàn cục `select:focus-visible { outline: 3px ... }` vẽ viền quanh chính thẻ `<select>`; thẻ này bắt đầu sau
  icon nên cạnh trái nằm giữa icon và chữ, chồng lên viền focus của `.mode-selector-wrap`.
- **Sửa:** `.mode-selector:focus, .mode-selector:focus-visible { outline: none; }`; viền focus do wrapper đảm nhận (bao icon + chữ).
- **Xác minh:** Playwright mock 10/10 (sáng/tối × chuột/bàn phím: select không còn outline, wrapper outline 2px bao icon);
  tương tác 30/30; `npm --prefix frontend test` 79/79. Build Dev; asset 8002 khớp; `/health` 200. Không commit.

### 2026-11-18 — Bỏ thanh trạng thái robot trống (frontend, Dev)

- **Vấn đề:** sau khi robot đi khắp màn hình, thanh `agent-presence.compact` dưới header (~75 px) gần như luôn trống:
  ô neo không có robot, dòng trạng thái rỗng ở `ready`, chỉ còn nút ⏸.
- **Thay đổi:** bỏ thanh. `AgentPresence` chỉ còn sân khấu chào; thêm `AgentStatus` (live region `sr-only`, vẫn thông báo
  trạng thái cho trình đọc màn hình) và `MotionToggle` (nút trên header cạnh nút giao diện). Robot khi câu trả lời bị cuộn khuất
  về góc phải vùng hội thoại (`corner`, thay `bar`). Vạch quét chuyển lên mép trên ô nhập. Grid workspace bớt 1 hàng.
  Bỏ CSS compact cũ; rule cũ `border:0` làm nút header mất viền → giới hạn lại cho `.agent-more-prompts`.
- **Xác minh:** `npm --prefix frontend test` 79/79 (test `corner` đỏ trước khi sửa). Playwright mock, không proxy: robot/bóng
  thoại 27/27 (thêm: không còn thanh, tin nhắn bắt đầu ngay dưới header, nút ở header, live region còn, robot về góc khi cuộn),
  motion 18/18, tương tác 30/30. Build vào `frontend/dist` Dev; asset 8002 khớp; `/health` 200. Không restart, không commit.

### 2026-11-17 — Robot đi khắp màn hình + bóng thoại truyện tranh (frontend, Dev)

- **Thêm:** `frontend/src/robot-path.js` (chọn đích theo ưu tiên: lỗi hiển thị → request đang chạy → preview → thẻ được
  hover/focus → đang gõ → tuần tra nhàn rỗi → chỗ nghỉ; tính vị trí + clamp + thời gian di chuyển) với
  `frontend/test/robot-path.test.js` (9 test); `components/RoamingRobot.jsx` (một robot duy nhất, `aria-hidden`, đặt tuyệt đối
  trong workspace, theo dõi bằng ResizeObserver/MutationObserver/scroll; bong bóng suy nghĩ "…", "?" , "!" theo trạng thái thật).
  `AgentPresence` chỉ còn ô neo trống (`data-robot-anchor`); `TaskLauncher` có `data-task-index`; `MessageList` có `data-latest`.
- **Bóng thoại:** tin nhắn người dùng bên phải, trợ lý bên trái; viền mực 2px, đổ bóng cứng, đuôi trỏ về người nói; trạng thái chờ là
  bóng viền đứt; bóng "pop" khi xuất hiện; bảng/code giữ bóng full width. Sáng/tối, phone, forced-colors.
- **Quyết định:** focus ô nhập không đủ để robot rời câu trả lời (app tự focus sau mỗi câu); chỉ khi người dùng gõ (`composing`).
  Tắt chuyển động / reduced-motion → robot đứng yên ở chỗ neo, không tuần tra, không di chuyển.
- **Xác minh:** `npm --prefix frontend test` 78/78. Playwright mock, không proxy: robot/bóng thoại 23/23 (hover thẻ, preview, working
  → câu trả lời, gõ → ô nhập, lỗi → banner lỗi, reduced/motion-off đứng yên, phone không tràn, không pageerror); motion 18/18;
  tương tác 30/30. Build vào `frontend/dist` Dev; asset 8002 khớp; `/health` 200. Không restart, không commit.

### 2026-11-17 — Giao diện "sống" ngoài con robot (frontend, Dev)

- **Thêm:** `frontend/src/motion.js` (helper thuần: `spotlightVars`, `canAnimate`, `taskTransitionName`, `runViewTransition`
  luôn áp dụng update đúng 1 lần kể cả khi API thiếu/lỗi) + `frontend/test/motion.test.js` (7 test, đỏ trước khi có module).
- **Hiệu ứng, đều gắn với trạng thái thật** (`data-agent-state` trên workspace = `resolveAgentPresence`): nền ambient đổi màu/tốc độ
  theo ready/working/answering/error/asking; thẻ tác vụ có đèn theo con trỏ + nghiêng ≤4° + icon nhún; chọn thẻ ↔ preview morph
  bằng View Transitions (`flushSync`); tin nhắn trượt vào; khung nhập "thở" và thanh robot có vạch quét chỉ khi đang xử lý;
  số nguồn bật lên khi đổi. Tắt hết bằng nút chuyển động robot, `prefers-reduced-motion` và forced-colors.
  Sửa `task-rise` fill-mode `both`→`backwards` (giữ `transform` làm mất tilt).
- **Xác minh:** `npm --prefix frontend test` 69/69. Playwright mock, không proxy: motion 18/18 (spotlight, tilt, view transition
  2 chiều, working→ambient/breathe/scan, dừng khi xong, toggle tắt drift, reduced-motion không tilt/drift/transition, phone không
  tràn, không pageerror) + tương tác cũ 30/30. Build vào `frontend/dist` Dev; asset 8002 khớp; `/health` 200. Không restart.
- **Còn lại:** View Transitions chỉ chạy ở Chromium/Safari mới; Firefox đổi trạng thái tức thì (đã có fallback).

### 2026-11-17 — Sửa fallback RAG và prompt echo trong dịch JA (Dev)

- Sửa hai call site `_no_information_answer(mode, question)` thành `_no_information_answer(mode)`; thêm 4 regression tests cho query/stream, MKAC/Research không có thông tin.
- Đưa hướng dẫn dịch query vào system message, user message chỉ chứa câu hỏi. Chặn prompt echo, retry tối đa một lần rồi giữ nguyên nội dung gốc; bỏ prefix hướng dẫn bị lặp. Nếu bản dịch thêm email context không có ở câu gốc, bỏ bản dịch để tránh định tuyến sai vào Gmail. Đây là phòng vệ cho lỗi đã thấy, không bảo đảm phát hiện mọi sai nghĩa của model.
- Xác minh cuối: backend suite 936 passed / 6 dependency deprecation warnings (loại trừ hai integration suites theo hướng dẫn); pyflakes trên file thay đổi và git diff --check sạch.
- Restart riêng app Dev sau preflight project meibook-dev, mount src Dev và port 8002. Health 200 sau startup. Live edited-task JA trên điện thoại: một SSE request 200, 18.2 s, working→ready, không error banner/pageerror/overflow. Lượt sản phẩm đã pass desktop/phone sau sửa fallback; nhánh thiếu thông tin được ép kiểm tra bằng unit tests, không khẳng định live lượt sản phẩm đi qua nhánh đó.
- Hai lượt lặp trước đó là cache hits, không tính là hai lần suy luận độc lập. Không gửi email/lịch, không sửa Production, chưa commit. Các lỗi được ghi trong entry UI bên dưới là kết quả trước khi sửa.


### 2026-11-17 — Màn hình chọn việc ít chữ hơn (frontend, Dev)

- **Yêu cầu:** ít chữ hơn nhưng vẫn tinh tế, người dùng vẫn hiểu. Đã đối chiếu NN/g (nhãn icon, progressive
  disclosure, gợi ý prompt), WCAG 2.2 (1.1.1, 2.2.2, 2.5.3, 2.5.8, 4.1.3), Material chips, W3C i18n.
- **Thay đổi:** robot + một tiêu đề `h1` duy nhất; bỏ dòng MEIBOOK/mode, hint và nút "Bắt đầu" trùng.
  Nút chuyển động thành icon (tên cố định + `aria-pressed`). Thẻ tác vụ: icon theo nghĩa (`iconKey` trong
  `task-launcher.js`, theo ID registry/nhãn VI/đại lượng QA) đặt trên nhãn ngắn, `title` = câu hỏi đầy đủ, số cột theo
  số thẻ. Dòng phụ: "Tự nhập" · "Gợi ý khác (n)" · nút ⓘ. Preview: ô sửa trực tiếp, Enter = thực hiện, Esc = quay lại;
  bỏ nút "Chỉnh câu hỏi" (`editSelectedTask` trong `main.jsx`). `word-break: auto-phrase` cho JA.
- **Xác minh:** `npm --prefix frontend test` 62/62. Playwright trên build tạm, server tĩnh không proxy, mọi API mock:
  30/30 (desktop + phone: chọn thẻ không gửi, Enter gửi đúng 1 request, Esc, ⓘ, tự nhập, không tràn, không lỗi).
  Số khối chữ vùng làm việc MKAC giảm 17 → 9. Build vào `frontend/dist` Dev; asset 8002 khớp; `/health` 200.
- **Live smoke 8002 (guest, JA, model thật qwen3.5:9b):** 6/8 lượt OK (MKAC 部署/残業規定, MES Lot, WMS prepared + query,
  tự nhập câu hỏi nghỉ phép 18 s / 5 nguồn / LiteLLM 200). UI đúng ở mọi lượt (chọn thẻ không gửi, đúng 1 `/query/stream`,
  robot working→ready/error, không tràn, không lỗi console). 2 lượt lỗi do **backend**, chưa sửa:
  1. `src/rag/rag_pipeline.py:318,517` gọi `_no_information_answer(mode, question)` nhưng hàm chỉ nhận `mode` (từ `050becb`)
     → TypeError khi MKAC rơi nhánh `general` (vd. "主な製品", sau khi web search lỗi).
  2. Lớp dịch JA→VI (`translate_query`) trả về nguyên prompt hướng dẫn thay vì câu dịch; prompt có chữ "Gửi email..." nên
     `parse_email_send_command` báo thiếu địa chỉ email → lỗi (câu "MKACの残業申請は誰の承認が必要ですか？").
  CCTVAI ẩn với guest; QA OFFLINE (ConnectTimeout) nên không thử. Script: `/tmp/meibook-ui-audit/live*.mjs`.

### 2026-11-17 — Chuẩn bị remote Qwen routing, TLS/VPN gated

- **Yêu cầu:** mọi tác vụ LLM thường dùng một Qwen3.5-9B Q4_K_M remote; Azure
  `gpt-5.4-mini` chỉ fallback tuần tự khi primary lỗi. Người dùng chốt telemetry
  hardware không được gửi tới remote/cloud và yêu cầu TLS/VPN trước dữ liệu thật.
- **Thay đổi trong Dev:** LiteLLM aliases 4 role đều trỏ đến một provider/env
  primary; bỏ alias cloud/OpenAI thứ hai và alias hardware. Compose bỏ Ollama env,
  host-gateway/proxy dependency/service khỏi topology web; ví dụ env để endpoint/key
  trống. `openai` từ client legacy map về primary; bỏ provider options per caller;
  hardware renderer deterministic và history hardware bị lọc ở API/frontend. Cập nhật
  README, AGENTS, Architecture/Deploy/MesEXPLAIN và model labels. Production không sửa.
- **Xác minh:** 196 tests pass qua `scripts/meibook-python`; Dev Compose config -q
  và git diff --check sạch tại lần chạy. Trước đó YAML syntax check tool Ruby/Node
  thiếu dependency; parse độc lập chưa làm được. Không gọi endpoint remote, không đọc
  `.env.docker`, không restart/rebuild container.
- **Blocker:** chưa có TLS/VPN endpoint được cung cấp/xác minh và key vận hành chưa
  cấu hình. Vì vậy không thể smoke-test wire thật hoặc kết luận model primary hoạt động.
  Ollama service/model trên host vẫn đang active; Dev runtime cũng chưa chuyển.
  Production chưa thay code/config hoặc restart. Không dừng Ollama, không xóa model.
- **Còn phải làm:** kiểm thử LiteLLM 1.83 với upstream giả để chứng minh
  `chat_template_kwargs.enable_thinking` passthrough và strip khỏi Azure, test ảnh,
  JSON/tools/stream/fallback; sửa tài liệu con còn stale và review `git diff` vì file
  Dev có thay đổi chưa commit từ trước. Sau TLS/VPN: user-approved Dev smoke → xin duyệt
  riêng Production rollout và Ollama stop. Không commit.

### 2026-11-17 — Robot hiện diện + sân khấu thích ứng (frontend, Dev)

- **Yêu cầu:** giao diện "sống" theo phương án C (robot dẫn dắt, lựa chọn là chính), chưa có giọng nói.
- **Thêm:** `frontend/src/agent-presence.js` (suy ra trạng thái từ busy/pending/status/timeline/stopped/error/QA clarification,
  không bịa tiến độ), `components/AgentRobot.jsx` (robot SVG 2.5D, mắt/đầu theo con trỏ, chạm và focus; rAF, dừng khi tab ẩn
  hoặc reduced-motion), `components/AgentPresence.jsx` (sân khấu lớn khi chưa có hội thoại, thanh gọn khi đã có; nút tắt chuyển động;
  nhãn trạng thái `role="status"`), `frontend/test/agent-presence.test.js` (6 test, fail trước khi có module).
- **Sửa:** `main.jsx` (thay icon empty state bằng robot, tối đa 4 gợi ý + "Xem thêm", vẫn dùng `sendMessage`/`handleQuickAnswerClick`);
  `styles.css` (khối "Agent presence", sáng/tối, phone, reduced-motion). Không đổi backend/API/SSE.
- **Xác minh:** `npm --prefix frontend test` 50/50 (baseline 44/44). Playwright trên build tạm + server tĩnh không proxy, mọi API mock:
  43/43 (sáng/tối, desktop/phone, ánh mắt theo con trỏ, working→complete, không tràn ngang, không lỗi console, reduced-motion dừng robot).
  Build vào `frontend/dist` Dev; asset 8002 khớp bản build; `/health` 200. Không restart Docker.
- **Sự cố cần biết:** một lần thăm dò Vite dev server không mock đã đi qua proxy mặc định `vite.config.js` tới cổng **8001 (Production)**,
  gọi các GET khởi động và `POST /sessions` (chỉ ghi log, không ghi Qdrant/DB). `vite.config.js` proxy về 8001 là rủi ro cho kiểm thử Dev.
- **Còn lại:** robot chưa có thao tác Có/Không mới (không có contract backend); chưa kiểm thử với model thật trên 8002.

### 2026-11-16 — Giữ bản 9B Q4_K_M để dành VRAM cho BGE/OCR

- **Quyết định mới của người dùng:** mọi vai trò local dùng `qwen3.5:9b`
  (Q4_K_M, file ~6.6 GB), không chọn bản Q8_0 vừa tải. Không xóa model nào.
- **Đã sửa trên Dev:** `litellm_config.yaml` (5 alias cùng tag Q4_K_M),
  `tests/test_litellm_routing_config.py`, `feature_list.json`, `progress.md`.
- **Xác minh:** 25 targeted tests passed; preflight xác nhận project `meibook-dev`,
  container `meibook-litellm-dev`, port `127.0.0.1:4001`, mount config từ Dev.
  Restart chỉ LiteLLM Dev; cả 5 alias smoke pass với fallback tắt, không có reasoning,
  header upstream `:11435`, attempted fallbacks 0. Web 8002 healthy.
  `ollama ps`: chỉ Q4_K_M đang loaded, 100% GPU, ~5.7 GB, context 8192.
  Tổng GPU 9808/16303 MiB (còn ~6.3 GiB trống tại thời điểm kiểm tra).
- **Còn lại:** docs/env examples chưa cập nhật (agent isolation guard chặn, không bypass).
  Production chưa rollout: file config vẫn Q8_0 từ bước trước, container chưa restart.
  Không chạy Production Compose hoặc xóa model. KHÔNG xóa `qwen3.5:9b` như kế hoạch cũ.

### 2026-11-16 — Hợp nhất mọi alias local về một model Ollama (trước quyết định Q4)

- **Mục tiêu:** bỏ Swift-27B ở máy LAN (`192.168.10.188:8998`, kiểm tra ngày
  2026-11-16 thấy connection refused), chạy mọi vai trò local trên một model host.
  `qwen3.5:14b` không tồn tại trên Ollama registry nên dùng `qwen3.5:9b-q8_0`.
- **Thay đổi (cả Dev và Production checkout, chưa commit):** `litellm_config.yaml`
  (5 alias local → `ollama_chat/qwen3.5:9b-q8_0`, `think: false`, bỏ `CHAT_LAN_*`);
  `tests/test_litellm_routing_config.py`, `tests/test_translation_service.py`;
  bỏ `CHAT_LAN_API_BASE` khỏi `docker-compose*.yml`; `.env*.example`; tài liệu
  (`AGENTS.md`, `README.md`, `Markdowns/{ARCHITECTURE,DEPLOY,MesEXPLAIN}.md`).
- **Đã kiểm tra:** pytest routing/model routes/translation 25 passed ở cả 2 checkout;
  `docker compose -f docker-compose.dev.yml config -q` OK; `git diff --check` sạch.
  Model chạy 100% GPU, khoảng 9 GB, context 8192; GPU tổng ~12.9/16.3 GB.
  Recreate `meibook-litellm-dev`: 5 alias trả lời với `fallbacks: []`, header
  `x-litellm-model-api-base` = `:11435`, 0 fallback. Smoke `/query/stream` trên 8002
  (guest, UI tiếng Nhật, mkac) trả lời đầy đủ trong khoảng 23 s, 14/14 request LiteLLM 200.
- **Chưa làm (cần xác nhận):** recreate `meibook-litellm` Production; sau đó mới
  `ollama rm qwen3.5:9b`. Trước khi Production chuyển, Ollama (`MAX_LOADED_MODELS=1`)
  sẽ phải đổi qua lại giữa 2 model khi có request coder của Production.
- **Rủi ro:** Dev và Production dùng chung một slot Ollama và GPU, nên request phải
  xếp hàng. Nếu Ollama tắt, chat/coder fallback sang Azure; hardware summary
  fail-closed. `.env.docker` thật vẫn còn key `CHAT_LAN_*` (không còn được dùng).

### 2026-10-31 — Thiết lập session harness

- **Mục tiêu:** harness cho các phiên agent; không đổi business logic.
- **Thay đổi:**
  - `CLAUDE.md`: thêm mục "Session Harness" (quy trình bắt đầu/kết thúc phiên,
    validation matrix, mô tả hook).
  - `AGENTS.md`: sửa 2 thông tin lỗi thời (`docker-compose.dev.yml` đã được track;
    frontend đã có `npm test`, vẫn chưa có lint).
  - Mới: `feature_list.json`, `progress.md`, `scripts/harness-check.sh`,
    `.claude/hooks/{session-context,guard-environment,guard-files,post-edit-check}.sh`
    và thư viện dùng chung `.claude/hooks/lib-paths.sh`.
  - `.claude/settings.json`: đăng ký thêm SessionStart, PreToolUse, PostToolUse hook.
- **Đã kiểm tra:** baseline ở "Current state"; kết quả kiểm thử hook và
  `scripts/harness-check.sh full` ghi ở dòng dưới.
- **Kết quả xác minh harness (2026-10-31):**
  - `scripts/harness-check.sh full`: 6/6 PASS (whitespace, pyflakes `src/`, frontend
    `node --test`, JSON, pytest 909 passed, `docker compose -f docker-compose.dev.yml
    config -q`). Thêm file có trailing whitespace thì `quick` trả exit 1; mode sai trả exit 2.
  - `guard-environment.sh`: 100/100 case payload khớp (34 allow, 27 deny, 39 ask);
    bộ chạy test được kiểm chéo bằng case cố tình sai. Hook chạy khoảng 10 ms.
  - `guard-files.sh`: 35/35 case khớp (14 allow, 11 deny, 10 ask).
  - `post-edit-check.sh`: báo đúng JSON lỗi, import thừa, trailing whitespace; im lặng
    với file sạch, file ngoài repo, file secret và dữ liệu runtime.
  - `session-context.sh`: 21 dòng trong Dev; không in gì ngoài 2 checkout Meibook.
  - Hook chỉ có hiệu lực từ phiên Claude Code mới (hoặc sau khi reload settings);
    phiên thiết lập không được hook mới bảo vệ.
  - Bộ case test hook nằm ngoài repo (`/tmp/meibook-harness-test/`), chưa thành
    test chính thức.
- **Phát hiện HR (không sửa trong phiên này):** các tên placeholder người dùng
  nghi ngờ không tồn tại trong DB nhân sự; ngược lại phần lớn tên trong fixture
  `tests/test_query_routing.py` trùng nhân viên thật → `hygiene.test_fixture_pii`.
- **Rủi ro:** hook dựa trên regex, chỉ là lưới an toàn; `.claude/` được track nên
  hook sẽ chạy cả ở checkout Production sau khi merge; Codex/agent khác không chạy
  Claude Code hook.
- **Bước tiếp theo:** review và commit theo nhóm; sửa fixture PII; smoke test
  `guard.cross_turn` trên cổng Dev 8002 khi được phép.
