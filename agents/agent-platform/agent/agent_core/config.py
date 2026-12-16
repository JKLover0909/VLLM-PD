"""Core configuration, read from environment variables / ``agent/.env``.

This module is domain-agnostic: it only describes how the generic agent engine
locates its data, logs, network port and LLM endpoint.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent          # agent/


def load_env(path: Path) -> None:
    """Load ``KEY=value`` pairs without overriding variables already in the environment."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip())


load_env(ROOT / ".env")

DATA_DIR = Path(os.getenv("AGENT_DATA_DIR", str(ROOT / "data")))
LOG_DIR = Path(os.getenv("AGENT_LOG_DIR", str(ROOT / "logs")))
PORT = int(os.getenv("AGENT_PORT", os.getenv("PORT", "8700")))
AGENT_DB = Path(os.getenv("AGENT_DB", str(DATA_DIR / "threads.sqlite")))

LLM_BASE_URL = os.getenv("LLM_BASE_URL", "http://127.0.0.1:8998/v1")
LLM_MODEL = os.getenv("LLM_MODEL", "Qwen3.5-9B-Q4_K_M")
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_THINKING = os.getenv("LLM_THINKING", "off").lower() == "on"
LLM_TIMEOUT_S = int(os.getenv("LLM_TIMEOUT_S", "120"))
LLM_SLOTS = int(os.getenv("LLM_SLOTS", "4"))
LLM_QUEUE_TIMEOUT_S = float(os.getenv("LLM_QUEUE_TIMEOUT_S", "60"))

AGENT_MAX_STEPS = int(os.getenv("AGENT_MAX_STEPS", "8"))
AGENT_ENGINE = os.getenv("AGENT_ENGINE", "graph")
AGENT_PENDING_TTL_MIN = int(os.getenv("AGENT_PENDING_TTL_MIN", "30"))

_raw_budget = int(os.getenv("AGENT_CONTEXT_BUDGET_TOKENS", "24000"))
AGENT_CONTEXT_BUDGET_TOKENS = max(12000, min(35000, _raw_budget))

_raw_reserve = int(os.getenv("AGENT_CONTEXT_RESERVE_TOKENS", "8000"))
AGENT_CONTEXT_RESERVE_TOKENS = min(_raw_reserve, AGENT_CONTEXT_BUDGET_TOKENS - 4000)

AGENT_CONTEXT_SUMMARY_MAX_TOKENS = int(os.getenv("AGENT_CONTEXT_SUMMARY_MAX_TOKENS", "700"))
AGENT_CONTEXT_SUMMARY_MIN_DROP_TOKENS = int(os.getenv("AGENT_CONTEXT_SUMMARY_MIN_DROP_TOKENS", "2500"))

AGENT_CONTEXT_HISTORY_BUDGET_TOKENS = AGENT_CONTEXT_BUDGET_TOKENS - AGENT_CONTEXT_RESERVE_TOKENS


def history_budget(
    budget: int | None = None,
    reserve: int | None = None,
) -> int:
    """Return effective history token budget (budget - clamped reserve >= 4000)."""
    b = AGENT_CONTEXT_BUDGET_TOKENS if budget is None else budget
    r = AGENT_CONTEXT_RESERVE_TOKENS if reserve is None else reserve
    clamped_b = max(12000, min(35000, b))
    clamped_r = min(r, clamped_b - 4000)
    return clamped_b - clamped_r

EMBEDDING_ENABLED = os.getenv("EMBEDDING_ENABLED", "true").lower() in ("true", "1", "yes", "on")
EMBEDDING_BASE_URL = os.getenv("EMBEDDING_BASE_URL", "http://127.0.0.1:8733/v1")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "bge-m3")
EMBEDDING_API_KEY = os.getenv("EMBEDDING_API_KEY", LLM_API_KEY)
EMBEDDING_INIT_TIMEOUT_S = float(os.getenv("EMBEDDING_INIT_TIMEOUT_S", "10.0"))
EMBEDDING_QUERY_TIMEOUT_S = float(os.getenv("EMBEDDING_QUERY_TIMEOUT_S", "1.2"))
EMBEDDING_COOLDOWN_S = float(os.getenv("EMBEDDING_COOLDOWN_S", "30.0"))
EMBEDDING_CACHE_DIR = Path(os.getenv("EMBEDDING_CACHE_DIR", str(DATA_DIR / "cache")))


@dataclass(frozen=True)
class DomainPaths:
    data_dir: Path
    log_dir: Path
    agent_db: Path
    embedding_cache_dir: Path
    kb_dir: Path


def paths_for(domain: str) -> DomainPaths:
    """Per-domain storage locations; env overrides are read at call time and namespaced by domain."""
    data_env = os.getenv("AGENT_DATA_DIR")
    log_env = os.getenv("AGENT_LOG_DIR")
    db_env = os.getenv("AGENT_DB")
    cache_env = os.getenv("EMBEDDING_CACHE_DIR")
    data_dir = Path(data_env) / domain if data_env else ROOT / "data" / domain
    log_dir = Path(log_env) / domain if log_env else ROOT / "logs" / domain
    if db_env:
        db = Path(db_env)
        agent_db = db.parent / domain / db.name
    else:
        agent_db = data_dir / "threads.sqlite"
    cache_dir = Path(cache_env) / domain if cache_env else data_dir / "cache"
    return DomainPaths(
        data_dir=data_dir,
        log_dir=log_dir,
        agent_db=agent_db,
        embedding_cache_dir=cache_dir,
        kb_dir=ROOT.parent / "knowledge" / domain,
    )


@dataclass(frozen=True)
class LLMSettings:
    base_url: str
    slots: int


def llm_settings(domain: str) -> LLMSettings:
    """Per-domain LLM endpoint and slot count, falling back to the global LLM_* values."""
    prefix = domain.upper()
    return LLMSettings(
        base_url=os.getenv(f"{prefix}_LLM_BASE_URL", LLM_BASE_URL),
        slots=int(os.getenv(f"{prefix}_LLM_SLOTS", str(LLM_SLOTS))),
    )
