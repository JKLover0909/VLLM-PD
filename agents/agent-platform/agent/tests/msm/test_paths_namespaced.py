"""MSM config must resolve per-domain paths via paths_for/llm_settings (Task 2b)."""
from __future__ import annotations

from domain.msm import config
from domain.msm.kb import KB

BASELINE_KB_CHUNKS = 66


def test_msm_paths_namespaced():
    assert config.KB_DIR == config.PROJECT / "knowledge" / "msm"
    assert config.DATA_DIR.name == "msm"
    assert config.LOG_DIR.name == "msm"
    assert config.AGENT_DB.parent.name == "msm"


def test_msm_kb_chunk_count_equals_baseline():
    kb = KB(embedding_provider=None)
    assert len(kb.chunks) == BASELINE_KB_CHUNKS
