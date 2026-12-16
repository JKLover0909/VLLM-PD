"""Core config must honour environment overrides with stable fallbacks."""
import importlib
import inspect
from pathlib import Path

import pytest

import agent_core.config as config

ENV_KEYS = ("AGENT_DATA_DIR", "AGENT_LOG_DIR", "AGENT_PORT", "PORT",
            "LLM_BASE_URL", "LLM_MODEL", "AGENT_ENGINE",
            "EMBEDDING_ENABLED", "EMBEDDING_BASE_URL", "EMBEDDING_MODEL",
            "EMBEDDING_API_KEY", "EMBEDDING_INIT_TIMEOUT_S",
            "EMBEDDING_QUERY_TIMEOUT_S", "EMBEDDING_COOLDOWN_S",
            "EMBEDDING_CACHE_DIR")


@pytest.fixture
def isolated_env(monkeypatch):
    for key in ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    yield
    monkeypatch.undo()
    importlib.reload(config)


def _reload(monkeypatch, **env):
    for key in ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    for key, value in env.items():
        monkeypatch.setenv(key, str(value))
    return importlib.reload(config)


def test_defaults(isolated_env, monkeypatch):
    cfg = _reload(monkeypatch)
    agent_dir = Path(config.__file__).resolve().parent.parent

    assert cfg.ROOT == agent_dir
    assert cfg.DATA_DIR == agent_dir / "data"
    assert cfg.LOG_DIR == agent_dir / "logs"
    assert cfg.PORT == 8700
    assert cfg.LLM_BASE_URL == "http://127.0.0.1:8998/v1"
    assert cfg.LLM_MODEL == "Qwen3.5-9B-Q4_K_M"
    assert cfg.AGENT_ENGINE == "graph"


def test_environment_overrides(isolated_env, monkeypatch):
    cfg = _reload(monkeypatch,
                  AGENT_DATA_DIR="/tmp/agent_data",
                  AGENT_LOG_DIR="/tmp/agent_logs",
                  AGENT_PORT="9999",
                  LLM_BASE_URL="http://llm.test/v1",
                  LLM_MODEL="test-model",
                  AGENT_ENGINE="legacy")

    assert cfg.DATA_DIR == Path("/tmp/agent_data")
    assert cfg.LOG_DIR == Path("/tmp/agent_logs")
    assert cfg.PORT == 9999
    assert cfg.LLM_BASE_URL == "http://llm.test/v1"
    assert cfg.LLM_MODEL == "test-model"
    assert cfg.AGENT_ENGINE == "legacy"


def test_port_fallback_and_precedence(isolated_env, monkeypatch):
    assert _reload(monkeypatch, PORT="8123").PORT == 8123
    assert _reload(monkeypatch, PORT="8123", AGENT_PORT="9999").PORT == 9999


def test_embedding_config_defaults(isolated_env, monkeypatch):
    cfg = _reload(monkeypatch)

    assert cfg.EMBEDDING_ENABLED is True
    assert cfg.EMBEDDING_BASE_URL.endswith(":8733/v1")
    assert 'os.getenv("EMBEDDING_BASE_URL", "http://127.0.0.1:8733/v1")' in inspect.getsource(cfg)
    assert cfg.EMBEDDING_MODEL == "bge-m3"
    assert cfg.EMBEDDING_API_KEY == cfg.LLM_API_KEY
    assert cfg.EMBEDDING_INIT_TIMEOUT_S == 10.0
    assert cfg.EMBEDDING_QUERY_TIMEOUT_S == 1.2
    assert cfg.EMBEDDING_COOLDOWN_S == 30.0
    assert cfg.EMBEDDING_CACHE_DIR == cfg.DATA_DIR / "cache"


def test_embedding_config_environment_overrides(isolated_env, monkeypatch):
    cfg = _reload(monkeypatch,
                  EMBEDDING_ENABLED="false",
                  EMBEDDING_BASE_URL="http://embed.test/v1",
                  EMBEDDING_MODEL="bge-m3-test",
                  EMBEDDING_API_KEY="secret",
                  EMBEDDING_INIT_TIMEOUT_S="3.5",
                  EMBEDDING_QUERY_TIMEOUT_S="0.8",
                  EMBEDDING_COOLDOWN_S="5",
                  EMBEDDING_CACHE_DIR="/tmp/embed_cache")

    assert cfg.EMBEDDING_ENABLED is False
    assert cfg.EMBEDDING_BASE_URL == "http://embed.test/v1"
    assert cfg.EMBEDDING_MODEL == "bge-m3-test"
    assert cfg.EMBEDDING_API_KEY == "secret"
    assert cfg.EMBEDDING_INIT_TIMEOUT_S == 3.5
    assert cfg.EMBEDDING_QUERY_TIMEOUT_S == 0.8
    assert cfg.EMBEDDING_COOLDOWN_S == 5.0
    assert cfg.EMBEDDING_CACHE_DIR == Path("/tmp/embed_cache")


def test_env_example_documents_embedding():
    text = (config.ROOT / ".env.example").read_text(encoding="utf-8")
    assert "EMBEDDING_BASE_URL=http://127.0.0.1:8733/v1" in text
    assert "EMBEDDING_COOLDOWN_S=30.0" in text
    assert "192.168.10.188:8733" in text
