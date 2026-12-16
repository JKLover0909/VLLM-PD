"""Live eval for the Abnormal agent against the read-only MES account.

Runs 20 Vietnamese scenarios through ``AbnormalService`` with the same
``readonly_abnormal_client`` path production uses, checks the tool names and
answer keywords, resolves `expected_total_check` live from the read backend,
writes ``results/latest.json`` and prints ``PASS x/20``. No MES write is possible:
the client session is gated to the four read endpoints.

    cd agent && /home/vtea/Projects/MSM-Agent/agent/.venv/bin/python eval/abnormal/run_eval.py
"""
from __future__ import annotations

import datetime as dt
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
# Isolated per-process DB: a run never inherits chat history from earlier runs.
os.environ.setdefault("AGENT_DB", str(Path(tempfile.mkdtemp(prefix="abnormal-eval-")) / "eval.sqlite"))

from agent_core.retrieval.embedding import from_config as embedding_from_config  # noqa: E402
from domain.abnormal import config, rules  # noqa: E402
from domain.abnormal.kb import KB  # noqa: E402
from domain.abnormal.readonly import readonly_abnormal_client  # noqa: E402
from domain.abnormal.service import AbnormalService  # noqa: E402

SCENARIOS_PATH = Path(__file__).with_name("scenarios.json")
RESULTS_PATH = Path(__file__).parent / "results" / "latest.json"


def _unix(date_text: str, end_of_day: bool = False) -> int:
    tz = ZoneInfo(config.TZ)
    value = dt.datetime.strptime(date_text, "%Y-%m-%d").replace(tzinfo=tz)
    if end_of_day:
        value = value.replace(hour=23, minute=59, second=59)
    return int(value.timestamp())


def resolve_expected_total(client, spec: dict | None) -> int | None:
    """Resolve the expected count with a read-only backend call, never a hard-coded number."""
    if not spec:
        return None
    method = spec["method"]
    abnormal = spec.get("abnormal", "AB_PRODUCT_MKHC")
    if method == "levels":
        rows = client.list_reports(abnormal=abnormal, limit=100)
        wanted = set(spec["levels"])
        return sum(1 for r in rows if str(r.get("Abnormal_Level") or "") in wanted)
    if method == "count":
        return client.count_reports(abnormal, dict(spec.get("condition") or {}))
    if method == "dates":
        cond = {"fromDate": _unix(spec["date_from"]),
                "toDate": _unix(spec["date_to"], end_of_day=True)}
        return client.count_reports(abnormal, cond)
    if method == "period":
        now = rules.now()
        first = now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
        last = now.replace(hour=23, minute=59, second=59, microsecond=0)
        cond = {"fromDate": int(first.timestamp()), "toDate": int(last.timestamp())}
        return client.count_reports(abnormal, cond)
    raise ValueError(f"unknown expected_total_check method: {method!r}")


def reported_total(out: dict) -> int | None:
    """Read the `total` emitted by search_reports/get_statistics, if any."""
    for call in out.get("tool_calls") or []:
        result = call.get("result")
        if isinstance(result, dict) and "total" in result:
            try:
                return int(result["total"])
            except (TypeError, ValueError):
                return None
    return None


def check(scenario: dict, out: dict, expected_total: int | None) -> dict:
    used = [c.get("tool") for c in (out.get("tool_calls") or [])]
    # An empty expected_tool list means the capability is validated by the answer alone
    # (e.g. KB chunks injected into the system prompt by the graph).
    tools_ok = not scenario["expected_tool"] or any(name in used for name in scenario["expected_tool"])
    answer = out.get("answer") or ""
    keywords_ok = all(
        any(alt.casefold() in answer.casefold() for alt in keyword.split("|"))
        for keyword in scenario["keywords"]
    )
    total_ok = None
    if scenario.get("expected_total_check") is not None:
        total_ok = reported_total(out) == expected_total
    passed = tools_ok and keywords_ok and total_ok is not False
    return {
        "tools_ok": tools_ok,
        "keywords_ok": keywords_ok,
        "expected_total": expected_total,
        "reported_total": reported_total(out),
        "total_ok": total_ok,
        "pass": passed,
    }


def main() -> None:
    scenarios = json.loads(SCENARIOS_PATH.read_text(encoding="utf-8"))["scenarios"]
    client = readonly_abnormal_client()
    svc = AbnormalService(kb=KB(embedding_provider=embedding_from_config()))
    results = []
    for index, sc in enumerate(scenarios, 1):
        tid = f"{sc['user']}:eval:{sc['id']}"
        svc.reset(tid)
        expected_total = resolve_expected_total(client, sc.get("expected_total_check"))
        t0 = time.perf_counter()
        try:
            out = svc.ask(client, tid, sc["text"])
        except Exception as exc:  # noqa: BLE001 - keep the sample set, record the failure
            print(f"  {sc['id']} error: {type(exc).__name__}: {exc}", file=sys.stderr)
            out = {"answer": f"LỖI: {type(exc).__name__}: {exc}", "tool_calls": []}
        seconds = round(time.perf_counter() - t0, 2)
        verdict = check(sc, out, expected_total)
        tools = [c.get("tool") for c in (out.get("tool_calls") or [])]
        row = {
            "id": sc["id"], "group": sc["group"], "user": sc["user"],
            "question": sc["text"], "expected_tool": sc["expected_tool"],
            "tools": tools, "answer": out.get("answer") or "",
            "seconds": seconds, "baseline_expect": sc.get("baseline_expect"),
            **verdict,
        }
        results.append(row)
        print(f"{index:>2}/20 {sc['id']:<4} {'PASS' if verdict['pass'] else 'FAIL'}"
              f" ({seconds:>5.1f}s) tools={tools} expected_total={expected_total}")

    summary = {
        "run_at": dt.datetime.now().isoformat(timespec="seconds"),
        "model": config.LLM_MODEL,
        "base_url": config.LLM_BASE_URL,
        "engine": config.AGENT_ENGINE,
        "passed": sum(r["pass"] for r in results),
        "total": len(results),
        "results": results,
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(
        json.dumps(summary, ensure_ascii=False, indent=1, default=str) + "\n",
        encoding="utf-8",
    )
    print(f"PASS {summary['passed']}/{summary['total']} -> {RESULTS_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
