"""One-off measurement of upstream calls and wall time per insight run (feature 019).

Read-only: signs in with the service account and runs run_pic_load / run_stuck
through the allowlisted client. Run it once against the test server to size
SERVICE_RUN_MAX_S; never point it at production without the owner's approval.
"""
from __future__ import annotations

import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # agent/

from domain.msm.client import MsmApiError                        # noqa: E402
from domain.msm.insight.service_insights import run_pic_load, run_stuck  # noqa: E402
from domain.msm.readonly import readonly_msm_client              # noqa: E402


def measure(client, runs: int = 3, sleep=time.sleep) -> dict:
    """Run each insight `runs` times, sleep(2) between runs; return calls and seconds."""
    out: dict = {}
    for name, fn in (("pic_load", run_pic_load), ("stuck", run_stuck)):
        calls: list[int] = []
        secs: list[float] = []
        for i in range(runs):
            t0 = time.perf_counter()
            result = fn(client)
            secs.append(time.perf_counter() - t0)
            calls.append(result["source_calls"])
            if i < runs - 1:
                sleep(2)
        out[name] = {"source_calls": calls, "secs": secs}
    return out


def summarize(secs: list[float]) -> dict:
    """min / median / max — with 3 runs p50 and p95 are not meaningful."""
    return {"min": min(secs), "max": max(secs), "median": statistics.median(secs)}


def main(client_factory=readonly_msm_client, runs: int = 3) -> int:
    try:
        client = client_factory()
        client.signin()
    except MsmApiError:
        print("signin failed, stopping (no retry, no other password)")
        return 2
    out = measure(client, runs=runs)
    for name in ("pic_load", "stuck"):
        s = summarize(out[name]["secs"])
        print(f"{name}: source_calls per run {out[name]['source_calls']}, "
              f"secs min {s['min']:.3f} / median {s['median']:.3f} / max {s['max']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
