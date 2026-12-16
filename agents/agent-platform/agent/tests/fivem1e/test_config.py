import importlib
import os

import domain.fivem1e.config
from domain.fivem1e import config


def test_paths_are_namespaced():
    assert config.DATA_DIR.name == "fivem1e"
    assert config.LOG_DIR.name == "fivem1e"
    assert config.KB_DIR.name == "fivem1e"


def test_llm_uses_domain_base_url_from_env():
    assert config.LLM_BASE_URL == "http://test-llm:8998/v1"


def test_chainlit_secret_override(monkeypatch):
    monkeypatch.setenv("CHAINLIT_AUTH_SECRET", "s0")
    monkeypatch.setenv("FIVEM1E_CHAINLIT_AUTH_SECRET", "s1")
    importlib.reload(domain.fivem1e.config)
    assert os.environ["CHAINLIT_AUTH_SECRET"] == "s1"


def test_memory_budget_defaults():
    assert config.HISTORY_BUDGET_TOKENS == 16000
    assert config.SUMMARY_MAX_TOKENS == 700
    assert config.SUMMARY_MIN_DROP_TOKENS == 2500
