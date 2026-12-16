"""Baseline/after probe for Abnormal single-request latency.

Sends 10 fixed single-part questions through the real ``AbnormalService`` and
the configured LLM, records wall time per request and writes p50/p95 to
``results/latency_latest.json``. The client is an offline read stub returning no
MES rows, so this measures graph + LLM latency, not data correctness, and cannot
mutate MES. No fake LLM is used.

    cd agent && /home/vtea/Projects/MSM-Agent/agent/.venv/bin/python eval/abnormal/measure_latency.py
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
os.environ["AGENT_ENGINE"] = "graph"
os.environ["EMBEDDING_ENABLED"] = "false"
os.environ.setdefault("AGENT_DB", str(Path(tempfile.mkdtemp(prefix="abnormal-latency-")) / "eval.sqlite"))

from agent_core import config as core_config  # noqa: E402
from domain.abnormal import config as abnormal_config  # noqa: E402
from domain.abnormal.service import AbnormalService  # noqa: E402

QUESTIONS = [
    "Cho tôi xem 5 báo cáo bất thường mới nhất.",
    "Chi tiết báo cáo Q0202-06-20261128-0011 có gì?",
    "Bản tin bất thường hôm nay có gì?",
    "Báo cáo nào bị kẹt lâu chưa xử lý?",
    "Công đoạn AOI là công đoạn nào?",
    "Tìm các case tương tự đã xử lý xong về lỗi oxi hóa chân hàn.",
    "Gợi ý khung 5 Why cho lỗi phồng rộp bo mạch.",
    "Nút tạo mới báo cáo bất thường nằm ở đâu?",
    "Có bao nhiêu báo cáo bất thường cấp A?",
    "Cảm ơn, hôm nay vậy là đủ rồi.",
]


class OfflineClient:
    """Minimal read-only client shape: no network, no writes."""

    username = "viewer"
    token = None

    def list_reports(self, *args, **kwargs):
        return []

    def count_reports(self, *args, **kwargs):
        return 0

    def get_product_reports(self, *args, **kwargs):
        return []

    def get_machine_reports(self, *args, **kwargs):
        return []

    def get_form(self, *args, **kwargs):
        return {}

    def get_processes(self):
        return []

    def get_machines(self):
        return []


def percentile(values: list[float], fraction: float) -> float:
    """Nearest-rank percentile: index ceil(fraction * n) - 1."""
    ordered = sorted(values)
    return ordered[max(0, math.ceil(fraction * len(ordered)) - 1)]


def main() -> int:
    svc = AbnormalService(kb=None)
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
        "base_url": abnormal_config.LLM_BASE_URL,
        "engine": core_config.AGENT_ENGINE,
        "p50": round(p50, 4),
        "p95": round(p95, 4),
        "requests": requests,
    }
    out = Path(__file__).parent / "results" / "latency_latest.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"model={result['model']}  p50={p50:.3f}s  p95={p95:.3f}s  (mean={statistics.mean(secs):.3f}s)")
    print(f"written: {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
