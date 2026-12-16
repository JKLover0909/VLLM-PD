"""Task C1: unit tests for eval/msm/measure_insight_calls.py (loaded by file path)."""
from __future__ import annotations

import importlib.util
from pathlib import Path

from domain.msm.client import MsmApiError
from fakes import FakeServiceClient

_SCRIPT = Path(__file__).resolve().parents[2] / "eval" / "msm" / "measure_insight_calls.py"
_spec = importlib.util.spec_from_file_location("measure", _SCRIPT)
measure = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(measure)


class _DeadSignin(FakeServiceClient):
    def signin(self):
        raise MsmApiError("signin 401: bad password")


def test_measure_returns_numbers_per_insight():
    client = FakeServiceClient({"MSM_MACHINE_GET_001": []})
    out = measure.measure(client, runs=2, sleep=lambda s: None)
    for name in ("pic_load", "stuck"):
        assert len(out[name]["source_calls"]) == 2
        assert len(out[name]["secs"]) == 2
        assert all(c > 0 for c in out[name]["source_calls"])
        assert all(s > 0 for s in out[name]["secs"])


def test_signin_failure_stops_with_exact_message_and_code_2(capsys):
    client = _DeadSignin({"MSM_MACHINE_GET_001": []})
    code = measure.main(client_factory=lambda: client, runs=3)
    out = capsys.readouterr().out
    assert code == 2
    assert out == "signin failed, stopping (no retry, no other password)\n"
    assert client.calls == 0


def test_summarize():
    s = measure.summarize([3.0, 1.0, 2.0])
    assert s == {"min": 1.0, "max": 3.0, "median": 2.0}
