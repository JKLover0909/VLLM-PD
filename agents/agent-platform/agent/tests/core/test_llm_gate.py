from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import threading
from unittest.mock import Mock

import pytest

import agent_core.llm as core_llm
from agent_core.llm import gate_for, _reset_gates

AGENT_DIR = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def reset_gates_fixture():
    _reset_gates()
    yield
    _reset_gates()


def test_same_url_same_gate():
    assert gate_for("http://a/v1", 4) is gate_for("http://a/v1/", 4)


def test_different_url_different_gate():
    assert gate_for("http://a/v1", 4) is not gate_for("http://b/v1", 4)


def test_slots_mismatch_first_wins(monkeypatch):
    recorder = Mock()
    monkeypatch.setattr(core_llm, "log", recorder)

    g1 = gate_for("http://c/v1", 2)
    g2 = gate_for("http://c/v1", 5)

    assert g1 is g2
    assert g1.acquire(blocking=False) is True
    assert g1.acquire(blocking=False) is True
    assert g1.acquire(blocking=False) is False

    recorder.assert_called_once_with(
        "llm.gate_slots_mismatch",
        base_url="http://c/v1",
        kept=2,
        ignored=5,
    )


def test_core_llm_gate_not_registered(tmp_path):
    env = {
        **os.environ,
        "PYTHONPATH": str(AGENT_DIR),
        "EMBEDDING_ENABLED": "false",
        "AGENT_DATA_DIR": str(tmp_path / "data"),
        "AGENT_LOG_DIR": str(tmp_path / "logs"),
    }
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import agent_core.llm as m; assert m._GATES == {}",
        ],
        env=env,
        check=True,
    )


def test_msm_llm_gate_is_registered(tmp_path):
    env = {
        **os.environ,
        "PYTHONPATH": str(AGENT_DIR),
        "EMBEDDING_ENABLED": "false",
        "AGENT_DATA_DIR": str(tmp_path / "data"),
        "AGENT_LOG_DIR": str(tmp_path / "logs"),
    }
    cmd = (
        "import domain.msm.llm as ml, agent_core.llm as m; "
        "assert ml.LLM_GATE is m.gate_for(ml.config.LLM_BASE_URL, ml.config.LLM_SLOTS); "
        "assert ml.LLM_GATE is not m.LLM_GATE"
    )
    subprocess.run(
        [sys.executable, "-c", cmd],
        env=env,
        check=True,
    )
