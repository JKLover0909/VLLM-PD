"""Hằng số cấu hình đọc từ biến môi trường cho API Gateway.

Tách khỏi ``main.py`` để mọi thiết lập vận hành (cổng, giới hạn upload, cache,
rate limit, đường dẫn) nằm gọn một chỗ, dễ tra cứu và điều chỉnh. ``main.py``
gọi ``load_dotenv()`` trước khi import module này nên các ``os.getenv`` ở đây đã
thấy giá trị trong ``.env``.
"""

import os
from pathlib import Path

QDRANT_HOST = os.getenv("QDRANT_HOST", "localhost")
QDRANT_PORT = int(os.getenv("QDRANT_PORT", 6333))
UPLOAD_DIR = Path(os.getenv("UPLOAD_DIR", "./uploads"))
RESEARCH_DEMO_DIR = Path(os.getenv("RESEARCH_DEMO_DIR", "./documents/Research"))
RESEARCH_DEMO_SESSION_ID = os.getenv(
    "RESEARCH_DEMO_SESSION_ID",
    "00000000-0000-4000-8000-000000000001",
)
DOCJP_COLLECTION_NAME = os.getenv("DOCJP_COLLECTION_NAME", "docjp_knowledge")
DOCJP_SESSION_ID = os.getenv("DOCJP_SESSION_ID", "docjp")
RESEARCH_TOPICS_PATH = Path(
    os.getenv("RESEARCH_TOPICS_PATH", "config/research_topics.json")
)
RESEARCH_CACHED_ANSWERS_PATH = Path(
    os.getenv("RESEARCH_CACHED_ANSWERS_PATH", "config/research_cached_answers.json")
)
RESEARCH_SCORE_THRESHOLD = float(os.getenv("RESEARCH_SCORE_THRESHOLD", "0.35"))
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
LITELLM_URL = os.getenv("LITELLM_URL", "http://localhost:4000/v1")
LITELLM_MASTER_KEY = os.getenv("LITELLM_MASTER_KEY", "sk-local")
AGENT_API_KEY = os.getenv("AGENT_API_KEY", "")
MAX_UPLOAD_SIZE_MB = int(os.getenv("MAX_UPLOAD_SIZE_MB", "25"))
MAX_UPLOAD_SIZE_BYTES = MAX_UPLOAD_SIZE_MB * 1024 * 1024
QUERY_RATE_LIMIT = int(os.getenv("QUERY_RATE_LIMIT_PER_MINUTE", "15"))
# General Chat (/chat/stream): tool-less freeform chat on the LAN vLLM through a
# dedicated LiteLLM alias with NO cloud fallback. Off unless the environment
# opts in (docker-compose.dev.yml enables it on Dev only).
CHAT_ENABLED = os.getenv("CHAT_ENABLED", "false").strip().lower() in {"1", "true", "yes", "on"}
# Selectable Chat models. The public labels double as the upstream model names
# used by litellm_config.yaml (literal there, so Production never needs new env).
CHAT_MODEL_VTEA_NAME = os.getenv("CHAT_MODEL_VTEA", "vtea-1.2")
CHAT_MODEL_HINGON_NAME = os.getenv("CHAT_MODEL_HINGON", "vtea-1.2-mini")
CHAT_MODEL_OLD_NAME = os.getenv(
    "CHAT_MODEL_OLD",
    "Old-Model",
)
# Neutral public label for the secondary (cloud) route; never the real names.
CHAT_FALLBACK_LABEL = "81-CuoiVoiDiHoc"
CHAT_DEFAULT_MODEL = os.getenv("CHAT_DEFAULT_MODEL", "vtea").strip().lower()
CHAT_RATE_LIMIT = int(os.getenv("CHAT_RATE_LIMIT_PER_MINUTE", "20"))
CHAT_MAX_CONCURRENCY = max(1, int(os.getenv("CHAT_MAX_CONCURRENCY", "4")))
CHAT_MAX_TOKENS = max(64, int(os.getenv("CHAT_MAX_TOKENS", "2048")))


def _flag(name: str, default: str) -> bool:
    return os.getenv(name, default).strip().lower() in {"1", "true", "yes", "on"}


# Chat extras. Each one is its own switch so a capability the model/network
# cannot deliver (vision, outbound web) stays hidden instead of failing.
WORK_AGENT_ENABLED = CHAT_ENABLED and _flag("WORK_AGENT_ENABLED", "false")
FACTORY_ROUTER_ENABLED = WORK_AGENT_ENABLED and _flag("FACTORY_ROUTER_ENABLED", "false")
# Unified read-only QA tools (Abnormal first) inside the Work agent. They
# only exist on the Work surface, so the Work switch gates this flag too.
QA_UNIFIED_TOOLS_ENABLED = WORK_AGENT_ENABLED and _flag("QA_UNIFIED_TOOLS_ENABLED", "false")
CHAT_CONTINUE_ENABLED = _flag("CHAT_CONTINUE_ENABLED", "true")
CHAT_FILES_ENABLED = _flag("CHAT_FILES_ENABLED", "true")
CHAT_WEB_SEARCH_ENABLED = _flag("CHAT_WEB_SEARCH_ENABLED", "false")
CHAT_VISION_ENABLED = _flag("CHAT_VISION_ENABLED", "false")
CHAT_EXPORT_ENABLED = _flag("CHAT_EXPORT_ENABLED", "true")
CHAT_EXPORT_RATE_LIMIT = int(os.getenv("CHAT_EXPORT_RATE_LIMIT_PER_HOUR", "60"))
CHAT_OCR_ENABLED = _flag("CHAT_OCR_ENABLED", "true")
CHAT_OCR_MAX_PAGES = max(1, int(os.getenv("CHAT_OCR_MAX_PAGES", "30")))
CHAT_MAX_FILE_MB = max(1, int(os.getenv("CHAT_MAX_FILE_MB", "10")))
CHAT_CONTEXT_CHARS = max(2000, int(os.getenv("CHAT_CONTEXT_CHARS", "9000")))
CHAT_UPLOAD_RATE_LIMIT = int(os.getenv("CHAT_UPLOAD_RATE_LIMIT_PER_HOUR", "30"))
CHAT_ATTACHMENT_TTL_SECONDS = max(
    60, int(os.getenv("CHAT_ATTACHMENT_TTL_SECONDS", "7200"))
)
# tavily | brave (need CHAT_WEB_API_KEY) | ddgs (no key; scrapes engines, unreliable).
CHAT_WEB_PROVIDER = os.getenv("CHAT_WEB_PROVIDER", "tavily").strip().lower()
CHAT_WEB_API_KEY = os.getenv("CHAT_WEB_API_KEY", "")
CHAT_WEB_MAX_RESULTS = max(1, int(os.getenv("CHAT_WEB_MAX_RESULTS", "5")))
CHAT_WEB_TIMEOUT = max(2, int(os.getenv("CHAT_WEB_TIMEOUT_SECONDS", "10")))
QUERY_RESPONSE_CACHE_TTL_SECONDS = max(
    0,
    int(os.getenv("QUERY_RESPONSE_CACHE_TTL_SECONDS", "600")),
)
QUERY_RESPONSE_CACHE_SIZE = max(
    0,
    int(os.getenv("QUERY_RESPONSE_CACHE_SIZE", "256")),
)
# MES snapshot là dữ liệu tĩnh tới lần re-import nên câu trả lời cache được lâu
# hơn nhiều (khóa cache đã gắn phiên bản snapshot nên re-import tự vô hiệu hóa).
MES_QUERY_CACHE_TTL_SECONDS = max(
    0,
    int(os.getenv("MES_QUERY_CACHE_TTL_SECONDS", "86400")),
)
# Tài liệu Research (DocJP) gần như tĩnh, chỉ đổi khi chạy lại script reindex,
# nên TTL dài hơn cache MKAC mặc định để tránh gọi lại LLM (15-20s) cho câu hỏi
# đã hỏi trước đó trong cùng research_topic.
RESEARCH_QUERY_CACHE_TTL_SECONDS = max(
    0,
    int(os.getenv("RESEARCH_QUERY_CACHE_TTL_SECONDS", "3600")),
)
MIN_QUERY_RESPONSE_SECONDS = max(
    0.0,
    float(os.getenv("MIN_QUERY_RESPONSE_SECONDS", "2.0")),
)
# Report deterministic chạy gần như tức thời, nên toàn bộ timeline hiện ra cùng
# lúc và người dùng thấy giả. Nhịp dưới đây chỉ giãn thời điểm phát SSE, không
# đổi dữ liệu: mỗi bước có khoảng dừng trước khi báo kết quả, và thẻ báo cáo
# hiện sau khi timeline đã chạy xong. Đặt 0 để tắt hoàn toàn (test dùng 0).
REPORT_STEP_PACING_SECONDS = max(
    0.0,
    float(os.getenv("REPORT_STEP_PACING_SECONDS", "0.55")),
)
# WMS snapshot validation is often deterministic and nearly instant. Space its
# already-completed milestones for a readable UX without changing verification.
# Set 0 to disable this presentation pacing; cap it to avoid excessive waiting.
WMS_VERIFICATION_STEP_PACING_SECONDS = min(
    1.0,
    max(
        0.0,
        float(os.getenv("WMS_VERIFICATION_STEP_PACING_SECONDS", "0.55")),
    ),
)
UPLOAD_RATE_LIMIT = int(os.getenv("UPLOAD_RATE_LIMIT_PER_HOUR", "10"))
UPLOAD_PROCESSING_CONCURRENCY = max(
    1, int(os.getenv("UPLOAD_PROCESSING_CONCURRENCY", "1"))
)
UPLOAD_QUEUE_SIZE = max(0, int(os.getenv("UPLOAD_QUEUE_SIZE", "4")))
ALLOWED_UPLOAD_EXTENSIONS = {
    ".pdf",
    ".docx",
    ".xlsx",
    ".pptx",
    ".html",
    ".htm",
    ".png",
    ".jpg",
    ".jpeg",
}
PREVIEW_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}
FRONTEND_DIST = Path(__file__).resolve().parents[2] / "frontend" / "dist"
EMPLOYEE_DIRECTORY_DB_PATH = Path(
    os.getenv("EMPLOYEE_DIRECTORY_DB_PATH", "data/employee_directory.sqlite")
)
QA_SURVEY_DB_PATH = Path(
    os.getenv("QA_SURVEY_DB_PATH", "data/qa_survey.sqlite")
)
ACCOUNT_DB_PATH = Path(os.getenv("ACCOUNT_DB_PATH", "data/accounts.sqlite"))
GOOGLE_CLIENT_ID = os.getenv("GOOGLE_CLIENT_ID", "").strip()
GOOGLE_ALLOWED_DOMAIN = os.getenv(
    "GOOGLE_ALLOWED_DOMAIN", "meiko.vn"
).strip().lower()
AUTH_SESSION_TTL_HOURS = max(
    1, int(os.getenv("AUTH_SESSION_TTL_HOURS", "12"))
)
AUTH_SESSION_SECURE_COOKIE = (
    os.getenv("AUTH_SESSION_SECURE_COOKIE", "false").lower()
    in {"1", "true", "yes", "on"}
)
EMPLOYEE_AUTH_DB_PATH = Path(
    os.getenv("EMPLOYEE_AUTH_DB_PATH", "data/employee_auth.sqlite")
)
EMPLOYEE_PASSWORD_AUTH_ENABLED = (
    os.getenv("EMPLOYEE_PASSWORD_AUTH_ENABLED", "false").lower()
    in {"1", "true", "yes", "on"}
)
EMPLOYEE_AUTH_ENFORCED = (
    os.getenv("EMPLOYEE_AUTH_ENFORCED", "false").lower()
    in {"1", "true", "yes", "on"}
)
# Dev/test only: accept passwords and reset codes over plain HTTP origins.
EMPLOYEE_AUTH_ALLOW_HTTP = (
    os.getenv("EMPLOYEE_AUTH_ALLOW_HTTP", "false").lower()
    in {"1", "true", "yes", "on"}
)
EMPLOYEE_AUTH_ORIGIN = os.getenv(
    "EMPLOYEE_AUTH_ORIGIN", "http://localhost:8002"
).strip()
MKAC_PAGE_IMAGE_DIR = Path(os.getenv("MKAC_PAGE_IMAGE_DIR", "mkac_processed/pages"))
DOCJP_PAGE_IMAGE_DIR = Path(os.getenv("DOCJP_PAGE_IMAGE_DIR", "docjp_processed/pages"))
ENABLE_AGENT = os.getenv("ENABLE_AGENT", "true").lower() in {"1", "true", "yes", "on"}
