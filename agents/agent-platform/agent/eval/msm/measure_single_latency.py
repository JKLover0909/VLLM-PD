"""Baseline/after probe for single-request latency with the real configured LLM.

Sends 10 fixed single-part questions through the existing MSM graph (no compound
gate), records wall time per request and reports p50/p95. The client is an
offline stub that returns no MSM rows: this measures graph + LLM latency, not
data correctness. No fake LLM is used.

    cd agent && .venv/bin/python eval/msm/measure_single_latency.py
"""
from __future__ import annotations

import json
import math
import os
import statistics
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

# Pin the runtime before importing domain modules; keep the probe off live data.
os.environ["AGENT_ENGINE"] = "graph"
os.environ["EMBEDDING_ENABLED"] = "false"
os.environ.setdefault("AGENT_DB", str(Path(tempfile.mkdtemp(prefix="msm-latency-")) / "threads.sqlite"))

from agent_core import config as core_config                     # noqa: E402
from domain.msm import config as msm_config                      # noqa: E402
from domain.msm.service import AgentService                      # noqa: E402

QUESTIONS = [
    "Tình hình thiết bị đo hôm nay thế nào?",
    "Có máy nào sắp đến hạn hiệu chuẩn trong 30 ngày tới không?",
    "Máy AGENT-T01 đang ở bước nào trong quy trình?",
    "Ai đang nhận email cảnh báo hiệu chuẩn?",
    "Bản tin hôm nay của tôi có gì?",
    "Kết quả MSA năm 2026 của máy AGENT-T01 thế nào?",
    "Kho dầu đặt ở đâu?",
    "Máy AGENT-T01 hạn hiệu chuẩn khi nào?",
    "Những máy nào đang quá hạn hiệu chuẩn?",
    "Cảm ơn, hôm nay vậy là đủ rồi.",
]


class OfflineClient:
    """Minimal client shape used by the toolbox: no network, no writes."""

    username = "admin"

    def rows(self, api_id: str, params: dict | None = None) -> list[dict]:
        return []

    def write(self, api_id: str, payload: dict, verb: str = "update") -> dict:
        raise AssertionError("latency probe must not write")


def percentile(values: list[float], fraction: float) -> float:
    """Nearest-rank percentile: index ceil(fraction * n) - 1."""
    ordered = sorted(values)
    return ordered[max(0, math.ceil(fraction * len(ordered)) - 1)]


def main() -> int:
    svc = AgentService(kb=None)
    client = OfflineClient()
    requests = []
    for i, question in enumerate(QUESTIONS):
        t0 = time.perf_counter()
        try:
            svc.ask(client, f"latency:{i}", question)
        except Exception as exc:  # noqa: BLE001 - record the failure, keep the sample set
            print(f"  request {i + 1} error: {type(exc).__name__}: {exc}", file=sys.stderr)
        seconds = time.perf_counter() - t0
        requests.append({"question": question, "seconds": round(seconds, 4)})
        print(f"  {i + 1:>2}/10  {seconds:.3f}s")

    secs = [item["seconds"] for item in requests]
    p50, p95 = percentile(secs, 0.50), percentile(secs, 0.95)
    result = {
        "model": core_config.LLM_MODEL,
        "base_url": msm_config.LLM_BASE_URL,
        "engine": core_config.AGENT_ENGINE,
        "p50": round(p50, 4),
        "p95": round(p95, 4),
        "requests": requests,
    }
    out = ROOT / "eval" / "msm" / "results" / "single_latency_latest.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"model={result['model']}  p50={p50:.3f}s  p95={p95:.3f}s  (mean={statistics.mean(secs):.3f}s)")
    print(f"written: {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
