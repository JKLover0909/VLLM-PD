import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

AGENT_DIR = Path(__file__).resolve().parents[2]
SCRIPT = AGENT_DIR / "eval" / "route_bench" / "run_route_bench.py"
_spec = importlib.util.spec_from_file_location("run_route_bench", SCRIPT)
bench = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bench)          # module level imports only the stdlib


@pytest.mark.parametrize("answer", [
    "Bộ phận Ép / Pressing có 12 báo cáo đang chờ.",
    "Ép: 12 báo cáo",
    "12 báo cáo đang chờ thuộc bộ phận Ép.",
])
def test_pair_in_accepts_name_next_to_count(answer):
    assert bench.pair_in(answer, bench.names("Ép / Pressing"), 12)


@pytest.mark.parametrize("answer", [
    "Ép có 3 báo cáo. Tổng cộng các bộ phận khác chiếm 12 báo cáo trong toàn bộ dữ liệu đang chờ xử lý.",
    "Bộ phận Ép có 120 báo cáo.",
    "Bộ phận Ép có 1.2 nghìn báo cáo.",
    "Có 12 báo cáo đang chờ.",
])
def test_pair_in_rejects_bare_or_far_digit(answer):
    assert not bench.pair_in(answer, bench.names("Ép / Pressing"), 12)


def test_fake_msm_is_rejected():
    run = subprocess.run([sys.executable, "-I", str(SCRIPT), "--domain", "msm", "--fake"],
                         capture_output=True, text=True, timeout=30)
    assert run.returncode == 2
    assert "--fake supports only --domain fivem1e" in run.stderr


def _snapshot() -> set[tuple[str, int]]:
    out = set()
    for folder in (AGENT_DIR / "data", AGENT_DIR / "logs", SCRIPT.parent):
        if folder.exists():
            for path in folder.rglob("*"):
                if path.is_file():
                    out.add((str(path), path.stat().st_mtime_ns))
    return out


def test_fake_run_writes_nothing_outside_its_temp_dir():
    env = {k: v for k, v in os.environ.items()
           if k not in ("AGENT_DATA_DIR", "AGENT_LOG_DIR", "AGENT_DB", "EMBEDDING_CACHE_DIR")}
    before = _snapshot()
    run = subprocess.run([sys.executable, "-I", str(SCRIPT), "--domain", "fivem1e", "--runs", "1", "--fake"],
                         capture_output=True, text=True, timeout=60, env=env)
    assert run.returncode == 0, run.stderr[-2000:]
    assert _snapshot() == before
    storage = next(line for line in run.stdout.splitlines() if line.startswith("storage="))
    root = storage.split()[0].removeprefix("storage=")
    assert "route_bench_" in root and not root.startswith(str(AGENT_DIR))
    assert f"agent_db={root}" in storage
    assert run.stdout.count(" run1 ") == 7
