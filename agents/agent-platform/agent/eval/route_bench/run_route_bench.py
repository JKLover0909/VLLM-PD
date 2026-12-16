#!/usr/bin/env python
"""Route bench: LLM rounds, tool calls, wall time and tool time per question, per domain.

Run from agent/:  .venv/bin/python -I eval/route_bench/run_route_bench.py --domain fivem1e --runs 3 --tag s9a
Live, read-only questions only. 5M1E credentials come from FIVEM1E_BENCH_USER / FIVEM1E_BENCH_PASSWORD
(never printed, never written). MSM uses the configured service account (MSM_USER / MSM_PASSWORD).
--fake runs the 5M1E cases against the unit-test fakes (no network, no LLM) to check the script.
Gold for 5M1E comes from raw rows (reports.filter_reports / count_reports), never from LLM output.
Writes results_<domain>_<tag>.json next to this file (git-ignored). Thread DBs, logs and the embedding
cache go to one fresh temp dir, set before any agent_core/domain import, so the bench never touches agent/data.
"""
import argparse
import json
import os
import re
import sys
import tempfile
import time
from pathlib import Path

AGENT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AGENT_DIR))
HERE = Path(__file__).resolve().parent

KET_HONEST = re.compile(r"không (?:có|xác định được) .{0,40}(?:thời điểm|thời gian|bao lâu)", re.IGNORECASE)
KET_CLAIM = re.compile(r"\d+\s+báo cáo\s+(?:bị|đang)\s+kẹt", re.IGNORECASE)
NEAR = 40   # max characters between a group name and its count in the answer


def isolate() -> Path:
    """Point every storage path at one fresh temp dir. Call before importing agent_core or domain."""
    root = Path(tempfile.mkdtemp(prefix="route_bench_"))
    os.environ["AGENT_DATA_DIR"] = str(root / "data")
    os.environ["AGENT_LOG_DIR"] = str(root / "logs")
    os.environ["AGENT_DB"] = str(root / "data" / "threads.sqlite")
    os.environ["EMBEDDING_CACHE_DIR"] = str(root / "cache")
    return root


def names(value: str) -> list[str]:
    """A catalogue name and its Vietnamese part: "Ép / Pressing" -> ["Ép / Pressing", "Ép"]."""
    short = value.split(" / ")[0].strip()
    return [value] if short == value else [value, short]


def pair_in(answer: str, labels: list[str], count: int) -> bool:
    """True when one label and the exact count appear within NEAR characters of each other, either order."""
    n = rf"(?<![\d.,]){count}(?![\d.,]\d|\d)"
    for label in labels:
        name = re.escape(label)
        if re.search(rf"{name}.{{0,{NEAR}}}?{n}|{n}.{{0,{NEAR}}}?{name}", answer, re.S | re.IGNORECASE):
            return True
    return False


def measure(start) -> dict:
    """Count LLM rounds and tool calls; sum tool_start->tool_end intervals. ``start()`` returns the stream."""
    rounds = calls = 0
    tool_s = 0.0
    started: list[float] = []
    answer, error = "", None
    t0 = time.perf_counter()
    for event in start():
        now = time.perf_counter()
        kind = event.get("type")
        if kind == "llm_wait":
            rounds += 1
        elif kind == "tool_start":
            calls += 1
            started.append(now)
        elif kind == "tool_end" and started:
            tool_s += now - started.pop(0)
        elif kind == "answer":
            answer = event.get("text") or ""
        elif kind == "error":
            error = event.get("code") or event.get("message") or "error"
        elif kind == "done":
            answer = (event.get("result") or {}).get("answer") or answer
    return {"rounds": rounds, "calls": calls, "wall_s": round(time.perf_counter() - t0, 2),
            "tool_s": round(tool_s, 2), "answer": answer, "error": error}


def gold_groups(rows, spec: dict) -> dict[str, int]:
    from domain.fivem1e import reports
    filters = {k: v for k, v in spec.items() if k != "group_by"}
    out = reports.count_reports(reports.filter_reports(rows, **filters), spec["group_by"])
    return {g["value"]: g["count"] for g in out["groups"]}


def check_fivem1e(case: dict, rows, answer: str) -> bool | None:
    """True/False when the case has a gold check, None for controls."""
    from domain.fivem1e import reports
    if case.get("ket") and (not KET_HONEST.search(answer) or KET_CLAIM.search(answer)):
        return False
    if "gold" in case:
        groups = gold_groups(rows, case["gold"])
        # Only groups whose count is not tied with the cut-off: ties may be listed in any order.
        ranked = sorted(groups.items(), key=lambda kv: -kv[1])
        cut = ranked[2][1] if len(ranked) > 2 else 0
        top = [(n, c) for n, c in ranked if c > cut][:3] or ranked[:1]
        total = sum(groups.values())
        return all(pair_in(answer, names(name), count) for name, count in top) and str(total) in answer
    if "gold_list" in case:
        count = len(reports.filter_reports(rows, **case["gold_list"]))
        return pair_in(answer, [case["label"]], count)
    return None


def run_fivem1e(args) -> list[dict]:
    from langgraph.checkpoint.memory import MemorySaver
    from domain.fivem1e.service import Fivem1eService

    if args.fake:
        sys.path.insert(0, str(AGENT_DIR / "tests" / "fivem1e"))
        from fivem1e_fakes import FakeClient, ScriptedLLM
        client = FakeClient()
        svc = Fivem1eService(llm=ScriptedLLM([{"content": "Không có thời điểm bắt đầu chờ. 3 báo cáo đang chờ.",
                                               "tool_calls": []}]), checkpointer=MemorySaver())
    else:
        from domain.fivem1e.client import Fivem1eClient
        client = Fivem1eClient(os.environ["FIVEM1E_BENCH_USER"], os.environ["FIVEM1E_BENCH_PASSWORD"])
        svc = Fivem1eService(checkpointer=MemorySaver())
    rows, _ = client.load_reports()
    first_id = sorted(str(r.get("Report_Id") or "") for r in rows)[-1]
    cases = json.loads((HERE / "fivem1e_cases.json").read_text(encoding="utf-8"))
    out = []
    for case in cases:
        question = case["q"].replace("{first_report_id}", first_id)
        for run in range(1, args.runs + 1):
            rec = measure(lambda: svc.ask_stream(client, f"bench:{args.tag}:{case['id']}:{run}", question,
                                                 views_delivered=True))
            rec.update({"id": case["id"], "class": case["class"], "q": question, "run": run,
                        "ok": check_fivem1e(case, rows, rec["answer"])})
            out.append(rec)
            print(f"{case['id']} run{run} rounds={rec['rounds']} calls={rec['calls']} "
                  f"wall={rec['wall_s']}s tool={rec['tool_s']}s ok={rec['ok']}", flush=True)
    return out


def run_msm(args) -> list[dict]:
    from agent_core.retrieval.embedding import from_config as embedding_from_config
    from domain.msm.client import MsmClient
    from domain.msm.kb import KB
    from domain.msm.service import AgentService

    client = MsmClient()
    client.signin()
    svc = AgentService(db_path=Path(tempfile.mkdtemp(prefix="route_bench_")) / "threads.sqlite",
                       kb=KB(embedding_provider=embedding_from_config()))
    cases = json.loads((HERE / "msm_cases.json").read_text(encoding="utf-8"))
    out = []
    for case in cases:
        for run in range(1, args.runs + 1):
            rec = measure(lambda: svc.ask_stream(client, f"bench:{args.tag}:{case['id']}:{run}", case["q"]))
            rec.update({"id": case["id"], "class": case["class"], "q": case["q"], "run": run, "ok": None})
            out.append(rec)
            print(f"{case['id']} run{run} rounds={rec['rounds']} calls={rec['calls']} "
                  f"wall={rec['wall_s']}s tool={rec['tool_s']}s", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", choices=("fivem1e", "msm"), required=True)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--tag", default="local")
    ap.add_argument("--fake", action="store_true")
    args = ap.parse_args()
    if args.fake and args.domain == "msm":
        ap.error("--fake supports only --domain fivem1e")
    root = isolate()
    if not args.fake:
        from agent_core.config import load_env
        load_env(AGENT_DIR / ".env")
    from agent_core import config
    print(f"storage={root} agent_db={config.AGENT_DB}", flush=True)
    recs = run_fivem1e(args) if args.domain == "fivem1e" else run_msm(args)
    if args.fake:
        return
    path = HERE / f"results_{args.domain}_{args.tag}.json"
    path.write_text(json.dumps(recs, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
