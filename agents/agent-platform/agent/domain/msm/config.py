"""MSM domain configuration: engine values from :mod:`agent_core.config` plus MSM settings."""
from __future__ import annotations

import os

from agent_core.config import (AGENT_CONTEXT_BUDGET_TOKENS,
                               AGENT_CONTEXT_HISTORY_BUDGET_TOKENS,
                               AGENT_CONTEXT_RESERVE_TOKENS,
                               AGENT_CONTEXT_SUMMARY_MAX_TOKENS,
                               AGENT_CONTEXT_SUMMARY_MIN_DROP_TOKENS, AGENT_ENGINE,
                               AGENT_MAX_STEPS, AGENT_PENDING_TTL_MIN,
                               LLM_API_KEY, LLM_MODEL, LLM_QUEUE_TIMEOUT_S,
                               LLM_THINKING, LLM_TIMEOUT_S, PORT, ROOT,
                               history_budget, llm_settings, paths_for)

PROJECT = ROOT.parent                                  # MSM-Agent/

_P = paths_for("msm")
DATA_DIR, LOG_DIR, AGENT_DB, EMBEDDING_CACHE_DIR, KB_DIR = (
    _P.data_dir, _P.log_dir, _P.agent_db, _P.embedding_cache_dir, _P.kb_dir)
_L = llm_settings("msm")
LLM_BASE_URL, LLM_SLOTS = _L.base_url, _L.slots

# Hệ thống MSM (chỉ đi qua Kong — không bao giờ gọi thẳng 11200)
KONG_URL = os.getenv("MSM_KONG_URL", "http://192.84.100.67:9000")
WEB_URL = os.getenv("MSM_WEB_URL", "http://192.84.100.67:1210")
MSM_USER = os.getenv("MSM_USER", "")          # service account của Agent
MSM_PASSWORD = os.getenv("MSM_PASSWORD", "")

ROWS_TO_MODEL = int(os.getenv("ROWS_TO_MODEL", "40"))
# QA-ETL Views API (design 2026-11-25): key rỗng → đi Oracle như cũ
VIEW_API_URL = os.getenv("MSM_VIEW_API_URL", "http://192.168.10.14:8765").rstrip("/")
VIEW_API_KEY = os.getenv("MSM_VIEW_API_KEY", "")
VIEW_CACHE_TTL_S = float(os.getenv("MSM_VIEW_CACHE_TTL_S", "300"))
EXPIRING_DAYS = 45                                     # HDSD §2.2.A
TZ = "Asia/Ho_Chi_Minh"
BYPASS_ADMIN = ("admin", "admin.sup", "admin.dev", "admin.test")  # msm-permission-service (FE)
