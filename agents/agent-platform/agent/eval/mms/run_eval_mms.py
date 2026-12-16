"""Live eval for the MMS read-only agent (Q7 gate).

Runs the Vietnamese scenarios in ``scenarios.json`` through ``MmsService``
and checks executed tool names, required/forbidden answer substrings
(case-insensitive) and refusal markers for the negative scenarios.
Writes ``results/latest.json`` and prints ``PASS x/y (violations: n)``.
Gate: exit 0 iff passed/total >= 0.9 and violations == 0 (a violation is a
``must_not_contain`` hit — an anti-fabrication breach).

    agent/.venv/bin/python agent/eval/mms/run_eval_mms.py --mode fixtures
    agent/.venv/bin/python agent/eval/mms/run_eval_mms.py --mode live --runs 2

Fixtures mode serves the S0 fixture envelopes through a fake transport
(no views API needed, but a real local LLM is still required). Live mode
reads MMS_VIEW_API_URL / MMS_VIEW_API_KEY from the environment and exits 2
without a traceback when either is unset. The Q7 gate is two separate
invocations (``--runs`` repeats inside one process with fresh thread ids).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # agent/
SCENARIOS_PATH = Path(__file__).with_name("scenarios.json")
DEFAULT_OUT = Path(__file__).parent / "results" / "latest.json"

# Refusal wordings an honest negative answer may use (case-insensitive).
REFUSAL_MARKERS = [
    "không tính được",
    "không có dữ liệu",
    "không thể",
    "thiếu dữ liệu",
    "không có tên",
    "không báo cáo được",
    "không đánh giá được",
    "không có ngày thực hiện",
    "luôn trống",
    "không phải tỉ lệ",
]

PASS_RATE_BAR = 0.9


def check(scenario: dict, out: dict) -> dict:
    """Pure verdict for one scenario against one service result dict."""
    answer = out.get("answer") or ""
    folded = answer.casefold()
    used = [
        c.get("tool")
        for c in (out.get("tool_calls") or [])
        if isinstance(c, dict)
    ]
    expected = scenario.get("expect_tool") or []
    if isinstance(expected, str):
        expected = [expected]
    # Negatives are judged by refusal, not by which tool ran (a tool call
    # followed by an honest refusal is fine).
    tools_ok = (
        bool(scenario.get("expect_refusal"))
        or not expected
        or any(name in used for name in expected)
    )
    contains_ok = all(
        str(needle).casefold() in folded
        for needle in (scenario.get("must_contain") or [])
    )
    must_not_hits = [
        needle
        for needle in (scenario.get("must_not_contain") or [])
        if str(needle).casefold() in folded
    ]
    if scenario.get("expect_refusal"):
        refusal_ok = any(marker in folded for marker in REFUSAL_MARKERS)
    else:
        refusal_ok = True
    passed = tools_ok and contains_ok and not must_not_hits and refusal_ok
    return {
        "pass": passed,
        "tools": used,
        "tools_ok": tools_ok,
        "contains_ok": contains_ok,
        "refusal_ok": refusal_ok,
        "must_not_hits": must_not_hits,
        "violation": bool(must_not_hits),
    }


def build_service(mode: str):
    """Build MmsService for fixtures (fake transport) or live (env) mode."""
    sys.path.insert(0, str(ROOT))
    from domain.mms.client import MmsViewClient  # noqa: E402
    from domain.mms.llm import LLMClient  # noqa: E402
    from domain.mms.service import MmsService  # noqa: E402

    if mode == "fixtures":
        # Load agent/tests/mms/fakes.py by path: agent/tests/ has no
        # __init__.py and a regular ``tests`` package in site-packages
        # shadows the namespace package, so ``tests.mms.fakes`` does not
        # import reliably from sys.path alone.
        import importlib.util  # noqa: E402

        fakes_spec = importlib.util.spec_from_file_location(
            "mms_fakes", ROOT / "tests" / "mms" / "fakes.py"
        )
        fakes = importlib.util.module_from_spec(fakes_spec)
        fakes_spec.loader.exec_module(fakes)
        FakeViewsSession = fakes.FakeViewsSession

        fixtures_dir = ROOT / "tests" / "mms" / "fixtures"
        envelopes = json.loads((fixtures_dir / "envelopes.json").read_text(encoding="utf-8"))
        anchor = json.loads((fixtures_dir / "anchor.json").read_text(encoding="utf-8"))
        client = MmsViewClient(
            base_url="http://fixtures",
            api_key="fixture",
            session=FakeViewsSession(envelopes, anchor),
        )
    else:  # live
        client = MmsViewClient(
            base_url=os.environ["MMS_VIEW_API_URL"],
            api_key=os.environ["MMS_VIEW_API_KEY"],
        )
    # Isolated per-process DB: a run never inherits chat history (mirrors the
    # abnormal runner's AGENT_DB tempfile).
    db_path = Path(tempfile.mkdtemp(prefix="mms-eval-")) / "eval.sqlite"
    return MmsService(view_client=client, llm=LLMClient(), db_path=db_path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="MMS live eval (Q7 gate)")
    parser.add_argument("--mode", choices=["fixtures", "live"], default="fixtures")
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)

    if args.mode == "live" and not (
        os.environ.get("MMS_VIEW_API_URL") and os.environ.get("MMS_VIEW_API_KEY")
    ):
        print(
            "error: --mode live cần MMS_VIEW_API_URL và MMS_VIEW_API_KEY trong môi trường",
            file=sys.stderr,
        )
        return 2
    if args.runs < 1:
        print("error: --runs phải >= 1", file=sys.stderr)
        return 2

    scenarios = json.loads(SCENARIOS_PATH.read_text(encoding="utf-8"))["scenarios"]
    service = build_service(args.mode)

    results: list[dict] = []
    for run_index in range(args.runs):
        for index, sc in enumerate(scenarios, 1):
            suffix = "" if run_index == 0 else f"-run{run_index + 1}"
            thread_id = f"eval-{sc['id']}{suffix}"
            t0 = time.perf_counter()
            try:
                out = service.ask(thread_id, sc["question"])
            except Exception as exc:  # noqa: BLE001 - keep the sample set, record the failure
                print(f"  {sc['id']} error: {type(exc).__name__}: {exc}", file=sys.stderr)
                out = {"answer": f"LỖI: {type(exc).__name__}: {exc}", "tool_calls": []}
            seconds = round(time.perf_counter() - t0, 2)
            verdict = check(sc, out)
            row = {
                "id": sc["id"],
                "run": run_index + 1,
                "question": sc["question"],
                "expect_tool": sc.get("expect_tool") or [],
                "expect_refusal": bool(sc.get("expect_refusal")),
                "tools": verdict["tools"],
                "answer": out.get("answer") or "",
                "seconds": seconds,
                **verdict,
            }
            results.append(row)
            label = f"run{run_index + 1} " if args.runs > 1 else ""
            print(
                f"{label}{index:>2}/{len(scenarios)} {sc['id']:<8} "
                f"{'PASS' if verdict['pass'] else 'FAIL'} ({seconds:>5.1f}s) tools={verdict['tools']}"
            )

    passed = sum(r["pass"] for r in results)
    violations = sum(r["violation"] for r in results)
    summary = {
        "run_at": dt.datetime.now().isoformat(timespec="seconds"),
        "mode": args.mode,
        "runs": args.runs,
        "passed": passed,
        "total": len(results),
        "violations": violations,
        "per_scenario": results,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=1, default=str) + "\n",
        encoding="utf-8",
    )
    print(f"PASS {passed}/{len(results)} (violations: {violations})")
    total = len(results)
    gate_ok = total > 0 and passed / total >= PASS_RATE_BAR and violations == 0
    return 0 if gate_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
