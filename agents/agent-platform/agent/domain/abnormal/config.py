"""Abnormal domain configuration: engine values from agent_core.config plus Abnormal settings."""
from __future__ import annotations

import os

from agent_core.config import (
    AGENT_ENGINE,
    AGENT_MAX_STEPS,
    AGENT_PENDING_TTL_MIN,
    LLM_API_KEY,
    LLM_MODEL,
    LLM_QUEUE_TIMEOUT_S,
    LLM_THINKING,
    LLM_TIMEOUT_S,
    PORT,
    ROOT,
    llm_settings,
    paths_for,
)

if os.getenv("ABNORMAL_CHAINLIT_AUTH_SECRET"):
    os.environ["CHAINLIT_AUTH_SECRET"] = os.environ["ABNORMAL_CHAINLIT_AUTH_SECRET"]

PROJECT = ROOT.parent  # monorepo root

_P = paths_for("abnormal")
DATA_DIR, LOG_DIR, AGENT_DB, EMBEDDING_CACHE_DIR, KB_DIR = (
    _P.data_dir, _P.log_dir, _P.agent_db, _P.embedding_cache_dir, _P.kb_dir)
_L = llm_settings("abnormal")
LLM_BASE_URL, LLM_SLOTS = _L.base_url, _L.slots

# Hệ thống MES MKAC
MES_API_URL = os.getenv("MES_API_URL", "http://192.86.0.226:1123")
MES_WEB_URL = os.getenv("MES_WEB_URL", "http://192.86.0.226:1122")
MES_USER = os.getenv("MES_USER", "viewer")
MES_PASSWORD = os.getenv("MES_PASSWORD", "123456")

ROWS_TO_MODEL = int(os.getenv("ROWS_TO_MODEL", "40"))
TZ = "Asia/Ho_Chi_Minh"
HISTORY_BUDGET_TOKENS = int(os.getenv("ABNORMAL_HISTORY_BUDGET_TOKENS", "16000"))
