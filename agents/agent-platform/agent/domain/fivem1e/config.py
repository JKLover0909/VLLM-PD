"""5M1E domain configuration: paths and LLM settings for the 5M1E Agent."""
from __future__ import annotations

import os

from agent_core.config import (
    LLM_API_KEY as CORE_LLM_API_KEY,
    LLM_MODEL as CORE_LLM_MODEL,
    LLM_QUEUE_TIMEOUT_S as CORE_LLM_QUEUE_TIMEOUT_S,
    LLM_THINKING as CORE_LLM_THINKING,
    LLM_TIMEOUT_S as CORE_LLM_TIMEOUT_S,
    ROOT,
    llm_settings,
    paths_for,
)

if os.getenv("FIVEM1E_CHAINLIT_AUTH_SECRET"):
    os.environ["CHAINLIT_AUTH_SECRET"] = os.environ["FIVEM1E_CHAINLIT_AUTH_SECRET"]

PROJECT = ROOT.parent

_P = paths_for("fivem1e")
DATA_DIR, LOG_DIR, AGENT_DB, EMBEDDING_CACHE_DIR, KB_DIR = (
    _P.data_dir, _P.log_dir, _P.agent_db, _P.embedding_cache_dir, _P.kb_dir)

_L = llm_settings("fivem1e")
LLM_BASE_URL, LLM_SLOTS = _L.base_url, _L.slots
LLM_API_KEY = os.getenv("FIVEM1E_LLM_API_KEY") or CORE_LLM_API_KEY
LLM_MODEL = os.getenv("FIVEM1E_LLM_MODEL") or CORE_LLM_MODEL
LLM_THINKING = os.getenv("FIVEM1E_LLM_THINKING", "off").lower() == "on"
LLM_TIMEOUT_S = int(os.getenv("FIVEM1E_LLM_TIMEOUT_S", str(CORE_LLM_TIMEOUT_S)))
LLM_QUEUE_TIMEOUT_S = float(
    os.getenv("FIVEM1E_LLM_QUEUE_TIMEOUT_S", str(CORE_LLM_QUEUE_TIMEOUT_S))
)

API_URL = os.getenv("FIVEM1E_API_URL", "http://192.86.0.225:3700").rstrip("/")
PAGE_SIZE = int(os.getenv("FIVEM1E_PAGE_SIZE", "240"))
MAX_PAGES = int(os.getenv("FIVEM1E_MAX_PAGES", "20"))
CACHE_TTL_S = float(os.getenv("FIVEM1E_CACHE_TTL_S", "60"))

# Tier B catalog API (system-wide aggregates). An empty key disables the catalog tools.
CATALOG_URL = os.getenv("FIVEM1E_CATALOG_URL", "http://192.168.10.14:8765").rstrip("/")
CATALOG_API_KEY = os.getenv("FIVEM1E_CATALOG_API_KEY", "")
CATALOG_CACHE_TTL_S = float(os.getenv("FIVEM1E_CATALOG_CACHE_TTL_S", "300"))

TZ = "Asia/Ho_Chi_Minh"

HISTORY_BUDGET_TOKENS = int(os.getenv("FIVEM1E_HISTORY_BUDGET_TOKENS", "16000"))
SUMMARY_MAX_TOKENS = int(os.getenv("FIVEM1E_SUMMARY_MAX_TOKENS", "700"))
SUMMARY_MIN_DROP_TOKENS = int(os.getenv("FIVEM1E_SUMMARY_MIN_DROP_TOKENS", "2500"))
