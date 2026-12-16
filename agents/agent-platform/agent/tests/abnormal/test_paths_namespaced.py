"""Abnormal config must resolve per-domain paths via paths_for/llm_settings (Task 3b)."""
from __future__ import annotations

import importlib
import os

import domain.abnormal.config
from domain.abnormal import config
from domain.abnormal.kb import KB

BASELINE_KB_CHUNKS = 25  # measured on knowledge/abnormal/ 2026-11-09 (R7; 21 was the section count)


def test_abnormal_paths_namespaced():
    assert config.KB_DIR == config.PROJECT / "knowledge" / "abnormal"
    assert config.DATA_DIR.name == "abnormal"
    assert config.LOG_DIR.name == "abnormal"


def test_abnormal_kb_chunk_count_equals_baseline():
    kb = KB()
    assert len(kb.chunks) == BASELINE_KB_CHUNKS


def test_abnormal_chainlit_secret_override(monkeypatch):
    monkeypatch.setenv("CHAINLIT_AUTH_SECRET", "s0")
    monkeypatch.setenv("ABNORMAL_CHAINLIT_AUTH_SECRET", "s1")
    importlib.reload(domain.abnormal.config)
    assert os.environ["CHAINLIT_AUTH_SECRET"] == "s1"
