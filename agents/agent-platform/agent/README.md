# MSM Agent — prototype "có tay chân"

| File | Vai trò |
|---|---|
| `domain/msm/client.py` | Gọi Kong: GET (phân biệt 20 API SQL trực tiếp), ghi `/insert|/update|/delete`, `from_token` (dùng JWT người dùng) |
| `domain/msm/rules.py` | Quy tắc port từ frontend: trạng thái hiển thị (`_handleStatus`), ngày Unix giây, cộng tháng |
| `domain/msm/actions.py` | Macro-action: validate → `PendingAction` (lưu `planner` + `params`) → `replan` khi xác nhận → `execute` (đúng thứ tự FE) → `verify` (đọc lại) |
| `domain/msm/tools/` | Tool registry (`registry.py`: `@tool`, thứ tự cố định `ORDER`), 11 tool đọc (`read.py`), 8 `propose_*` (`write.py`), `Toolbox` (`toolbox.py`: quyền, upload, thao tác chờ, `confirm()` soạn lại + so dấu vân tay trước khi ghi, audit) |
| `domain/msm/llm.py` | Client llama-server OpenAI-compatible: `LLM.chat(messages, tools, tool_choice)` |
| `domain/msm/prompts.py` | Hằng `SYSTEM` — system prompt của agent |
| `domain/msm/agent.py` | Vòng ReAct trên llama-server; guard chống bịa thao tác; memory thực thể |
| `domain/msm/graph/` | LangGraph: `state.py` (State, Ctx, load_tb/dump_tb), `nodes.py` (context → route → llm ⇄ tools → guard → answer; decision → execute), `build.py`, `guards.py` (guard dùng chung với engine cũ) |
| `domain/msm/service.py` | `AgentService`: lớp duy nhất server/eval gọi; `AGENT_ENGINE=graph` (mặc định, checkpointer SQLite `agent/data/msm/threads.sqlite`) hoặc `legacy`; khoá theo thread; file tải lên lưu `agent/data/msm/uploads/` |
| `domain/msm/extract.py` | Đọc chứng chỉ ảnh/PDF bằng Qwen vision (`--mmproj`), chuẩn hoá ngày, đối chiếu MSM |
| `domain/msm/insight/digest.py` + `apps/msm/digest_cli.py` | Bản tin buổi sáng theo PIC (chỉ đọc): quá hạn / sắp hạn / đang làm + bước tiếp / MSA đến hạn; JSON·MD·HTML; `GET /agent/digest` |
| `domain/msm/kb.py` | RAG BM25 trên KB 03/04/05 (không index file 02; che cột/chuỗi mật khẩu khi index) |
| `apps/msm/server.py` | FastAPI: endpoint cũ `/agent/chat|confirm|cancel|upload|digest` (panel), include `api_v1`, mount Chainlit `/chat`, `/` → `/chat`, demo cũ `/legacy` |
| `apps/msm/api_v1.py` | Agent API v1 `/agent/v1/*` (hợp đồng `specs/001-pilot-demo-ui/contracts/agent-api-v1.md`, doc 17) |
| `apps/msm/chainlit_app.py` + `chainlit_ui.py` + `chainlit_store.py` | Trang dùng thử: đăng nhập MSM, bản tin, câu gợi ý, bước tool, thẻ Xác nhận/Huỷ, upload chứng chỉ, mở lại hội thoại, 👍/👎; cấu hình `apps/msm/.chainlit/`, logo `apps/msm/public/` |
| `apps/msm/deps.py` | Dùng chung giữa server, API v1 và Chainlit: `SVC` (AgentService), cache MsmClient theo JWT/username |
| `domain/msm/feedback.py` + `apps/msm/feedback_export.py` | Góp ý 👍/👎 (`agent/data/msm/feedback.sqlite`), xuất CSV/JSONL |
| `web/msm/msm-agent-panel.js` + `web/_shared/agent-panel-base.js` | Panel nhúng web MSM (1 thẻ script); base chứa CSS/chat flow dùng chung cho MSM và Abnormal |
| `apps/msm/cli.py` | Chat terminal |
| `tests/msm/` | Unit test **không cần LLM/mạng** (quy tắc, kỳ MSA, ngày, che mật khẩu): `pytest agent/tests/msm` |
| `eval/run_eval.py` | 28 kịch bản (đọc / ghi vòng đời / guardrail) chạy với LLM thật → `eval/results/latest.json` (lịch sử: `eval/results/results_run*.json`) |
| `eval/load/` | Thử tải LLM (chọn `-np`, doc 15), đo cache khác người (`cache_check.py`), thử tải qua API v1 (`bench_service.py --users 8 --minutes 5 [--think 20]`) |

Chạy: xem `docs/README.md` §"Cách chạy nhanh". Cấu hình: `.env` (mẫu `.env.example`).

LLM cần chạy kèm `--mmproj ~/.lmstudio/models/lmstudio-community/Qwen3.5-9B-GGUF/mmproj-Qwen3.5-9B-BF16.gguf` để đọc chứng chỉ. Chứng chỉ mẫu (giả lập): `eval/make_fixtures.py` → `eval/fixtures/`.
