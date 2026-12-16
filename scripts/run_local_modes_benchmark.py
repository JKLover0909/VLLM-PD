#!/usr/bin/env python3
"""Run the Meibook local-modes benchmark against a live Meibook API endpoint.

Scores each case against deterministic ground-truth rules (facts, citations,
Japanese script compliance, abstention, latency, and whether a shortcut cache
or curated quick answer intercepted the LLM). Designed to compare model
configurations A/B/C/D under identical conditions.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import statistics
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

ABSTENTION_RE = re.compile(
    r"(không\s+tìm\s+thấy|chưa\s+tìm\s+thấy|không\s+có\s+thông\s+tin|"
    r"không\s+có\s+dữ\s+liệu|không\s+được\s+quy\s+định|không\s+hỗ\s+trợ|"
    r"không\s+có\s+(bất\s+kỳ\s+)?(điều\s+khoản|quy\s+định|con\s+số|mức)|"
    r"chưa\s+nhận\s+diện|ngoài\s+phạm\s+vi|chưa\s+có\s+đủ|"
    r"(không|chưa)\s+thể\s+(xác\s+định|trả\s+lời|kiểm\s+chứng|tra\s+cứu|tính)|"
    r"không\s+lưu|không\s+chứa|không\s+tồn\s+tại|"
    r"見つかりません|見当たりません|情報がありません|記載がありません|"
    r"含まれていません|対応していません|データがありません|確認できません|"
    r"範囲外|存在しません)",
    re.IGNORECASE,
)

# Hiragana + Katakana: distinguishes genuine Japanese from pure Chinese output.
KANA_RE = re.compile(r"[぀-ヿ]")
CJK_RE = re.compile(r"[一-鿿]")
VIETNAMESE_DIACRITIC_RE = re.compile(
    r"[ăâđêôơưĂÂĐÊÔƠƯáàảãạấầẩẫậắằẳẵặéèẻẽẹếềểễệíìỉĩịóòỏõọốồổỗộớờởỡợúùủũụứừửữựýỳỷỹỵ]"
)
THINK_TAG_RE = re.compile(r"<think>|</think>", re.IGNORECASE)
JA_META_LEAK_RE = re.compile(r"ユーザーは日本語で質問しているため|日本語で回答します")


def _contains_token(text: str, token: str) -> bool:
    """Case-insensitive substring check with digit-boundary care for bare numbers."""
    if not token:
        return True
    if re.fullmatch(r"\d+", token):
        # Allow legal/Vietnamese leading zero such as "03 năm" matching "3".
        return bool(re.search(rf"(?<!\d)0?{re.escape(token)}(?!\d)", text))
    return token.lower() in text.lower()


def classify_language_quality(answer: str) -> dict[str, Any]:
    """Check Japanese script presence and detect Chinese/Vietnamese drift or meta-leaks."""
    text = answer or ""
    kana = len(KANA_RE.findall(text))
    cjk = len(CJK_RE.findall(text))
    vi_chars = len(VIETNAMESE_DIACRITIC_RE.findall(text))
    # Pure Chinese drift: predominantly Hanzi with no Kana and no Vietnamese prose.
    chinese_drift = cjk >= 10 and kana == 0 and vi_chars < 5
    return {
        "has_kana": kana >= 3,
        "kana_count": kana,
        "cjk_count": cjk,
        "vi_diacritic_count": vi_chars,
        "chinese_drift": chinese_drift,
        "think_tag_leak": bool(THINK_TAG_RE.search(text)),
        "ja_meta_leak": bool(JA_META_LEAK_RE.search(text)),
    }


def score_case(case: dict[str, Any], outcome: dict[str, Any]) -> dict[str, Any]:
    """Deterministically score one benchmark outcome against case ground truth."""
    answer = str(outcome.get("answer") or "")
    sources = outcome.get("sources") or []
    error = outcome.get("error") or ""
    lang_info = classify_language_quality(answer)

    failures: list[str] = []
    if error:
        failures.append(f"http_error:{error}")
    if not answer.strip():
        failures.append("empty_answer")

    if case.get("must_abstain"):
        abstained = bool(ABSTENTION_RE.search(answer)) or outcome.get("answer_scope") == "general"
        if not abstained:
            failures.append("failed_to_abstain")
    else:
        for tok in case.get("must_contain_all") or []:
            if not _contains_token(answer, tok):
                failures.append(f"missing:{tok}")
        for group in case.get("must_contain_any_groups") or []:
            if group and not any(_contains_token(answer, opt) for opt in group):
                failures.append(f"missing_any:{'/'.join(group)}")

    if case.get("require_sources") and len(sources) == 0:
        failures.append("missing_sources")

    if case.get("require_japanese"):
        if lang_info["chinese_drift"]:
            failures.append("chinese_drift")
        elif not lang_info["has_kana"]:
            failures.append("not_japanese")

    if lang_info["think_tag_leak"]:
        failures.append("think_tag_leak")

    return {
        "passed": len(failures) == 0,
        "failures": failures,
        "source_count": len(sources),
        **lang_info,
    }


def _http_json(
    url: str,
    *,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    timeout: float = 150.0,
) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def run_stream_query(
    base_url: str,
    payload: dict[str, Any],
    *,
    timeout: float = 150.0,
) -> dict[str, Any]:
    """Call POST /query/stream and collect answer, sources, meta, status trail, timings."""
    url = f"{base_url.rstrip('/')}/query/stream"
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        method="POST",
    )
    started = time.monotonic()
    first_token_ms: float | None = None
    tokens: list[str] = []
    sources: list[dict[str, Any]] = []
    meta: dict[str, Any] = {}
    statuses: list[str] = []
    error = ""

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                body = line[5:].strip()
                if not body or body == "[DONE]":
                    continue
                try:
                    event = json.loads(body)
                except json.JSONDecodeError:
                    continue
                etype = event.get("type")
                if etype == "status":
                    msg = str(event.get("message") or "").strip()
                    if msg:
                        statuses.append(msg)
                elif etype == "sources":
                    sources = list(event.get("sources") or [])
                elif etype == "meta":
                    meta = dict(event)
                elif etype == "token":
                    chunk = str(event.get("content") or "")
                    if chunk and first_token_ms is None:
                        first_token_ms = (time.monotonic() - started) * 1000.0
                    tokens.append(chunk)
                elif etype == "replace":
                    tokens = [str(event.get("content") or "")]
                elif etype == "error":
                    error = str(event.get("message") or event.get("code") or "stream_error")
    except urllib.error.HTTPError as exc:
        error = f"HTTP_{exc.code}"
    except Exception as exc:  # noqa: BLE001 - benchmark must record and continue
        error = type(exc).__name__

    total_ms = (time.monotonic() - started) * 1000.0
    answer = "".join(tokens).strip()
    cache_hit = bool(meta.get("cache")) or any(
        "đã chuẩn bị" in s or "trước đó" in s or "準備済み" in s or "以前の処理" in s
        for s in statuses
    )
    return {
        "answer": answer,
        "sources": sources,
        "model": meta.get("model", ""),
        "answer_scope": meta.get("answer_scope", ""),
        "wms_metadata": meta.get("wms_metadata"),
        "cache_flag": meta.get("cache"),
        "shortcut_detected": cache_hit,
        "statuses": statuses,
        "first_token_ms": round(first_token_ms, 1) if first_token_ms is not None else None,
        "total_ms": round(total_ms, 1),
        "error": error,
    }


def work_payload(case: dict[str, Any], employee_id: str, model_id: str) -> dict[str, Any]:
    """Body for POST /work/stream (one unified agent; the model picks the tools)."""
    return {
        "question": case["question"],
        "employee_id": employee_id,
        "ui_language": case["ui_language"],
        "model_id": model_id,
        "research_topic": case.get("research_topic") or "general_affairs",
        "research_scopes": ["company", "research"],
    }


def run_work_query(
    base_url: str,
    payload: dict[str, Any],
    *,
    timeout: float = 150.0,
) -> dict[str, Any]:
    """Call POST /work/stream and collect answer, sources, tools used, timings."""
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/work/stream",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        method="POST",
    )
    started = time.monotonic()
    first_token_ms: float | None = None
    tokens: list[str] = []
    sources: list[dict[str, Any]] = []
    meta: dict[str, Any] = {}
    tools: list[str] = []
    unverified_tools = 0
    error = ""
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                try:
                    event = json.loads(line[5:].strip())
                except json.JSONDecodeError:
                    continue
                etype = event.get("type")
                if etype == "sources":
                    sources = list(event.get("sources") or [])
                elif etype == "meta":
                    meta = dict(event)
                elif etype == "work_tools":
                    items = event.get("items") or []
                    tools = [str(item.get("name")) for item in items]
                    unverified_tools = sum(1 for item in items if item.get("unverified"))
                elif etype == "token":
                    chunk = str(event.get("content") or "")
                    if chunk and first_token_ms is None:
                        first_token_ms = (time.monotonic() - started) * 1000.0
                    tokens.append(chunk)
                elif etype == "error":
                    error = str(event.get("message") or event.get("code") or "stream_error")
    except urllib.error.HTTPError as exc:
        error = f"HTTP_{exc.code}"
    except Exception as exc:  # noqa: BLE001 - benchmark must record and continue
        error = type(exc).__name__
    return {
        "answer": "".join(tokens).strip(),
        "sources": sources,
        "model": meta.get("model", ""),
        "answer_scope": "work",
        "tools_used": tools,
        "unverified_tool_results": unverified_tools,
        "statuses": [],
        "shortcut_detected": False,
        "first_token_ms": round(first_token_ms, 1) if first_token_ms is not None else None,
        "total_ms": round((time.monotonic() - started) * 1000.0, 1),
        "error": error,
    }


def summarize_results(records: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(records)
    passed = sum(1 for r in records if r["score"]["passed"])
    latencies = [r["outcome"]["total_ms"] for r in records if not r["outcome"]["error"]]
    p50 = round(statistics.median(latencies), 1) if latencies else None
    p95 = (
        round(sorted(latencies)[min(len(latencies) - 1, math.ceil(len(latencies) * 0.95) - 1)], 1)
        if latencies
        else None
    )
    by_category: dict[str, dict[str, Any]] = {}
    for r in records:
        cat = r["case"]["category"]
        bucket = by_category.setdefault(
            cat, {"total": 0, "passed": 0, "latencies": [], "failures": []}
        )
        bucket["total"] += 1
        if r["score"]["passed"]:
            bucket["passed"] += 1
        else:
            bucket["failures"].append({"id": r["case"]["id"], "reasons": r["score"]["failures"]})
        if not r["outcome"]["error"]:
            bucket["latencies"].append(r["outcome"]["total_ms"])

    category_summary = {}
    for cat, b in by_category.items():
        category_summary[cat] = {
            "passed": b["passed"],
            "total": b["total"],
            "pass_rate": round(b["passed"] / b["total"], 3) if b["total"] else 0.0,
            "median_ms": round(statistics.median(b["latencies"]), 1) if b["latencies"] else None,
            "failures": b["failures"],
        }

    return {
        "total": total,
        "passed": passed,
        "pass_rate": round(passed / total, 3) if total else 0.0,
        "errors": sum(1 for r in records if r["outcome"]["error"]),
        "shortcuts_hit": sum(1 for r in records if r["outcome"]["shortcut_detected"]),
        "ja_chinese_drift": sum(1 for r in records if r["score"]["chinese_drift"]),
        "ja_meta_leaks": sum(1 for r in records if r["score"]["ja_meta_leak"]),
        "think_tag_leaks": sum(1 for r in records if r["score"]["think_tag_leak"]),
        "latency_ms": {
            "median": p50,
            "p95": p95,
            "mean": round(statistics.mean(latencies), 1) if latencies else None,
        },
        "by_category": category_summary,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Meibook local-modes benchmark.")
    parser.add_argument("--config-label", required=True, help="Label e.g. A_qwen35_9b or D_nemotron")
    parser.add_argument("--base-url", default="http://127.0.0.1:8002")
    parser.add_argument("--dataset", default="eval/benchmark_local_modes.json")
    parser.add_argument("--out", required=True, help="Output JSON report path")
    parser.add_argument("--employee-id", default="000000")
    parser.add_argument("--timeout", type=float, default=150.0)
    parser.add_argument("--pause-seconds", type=float, default=0.2)
    parser.add_argument("--only", default="", help="Comma-separated case IDs to run")
    parser.add_argument(
        "--endpoint", choices=("query", "work"), default="query",
        help="query = legacy per-mode pipeline; work = unified tool-calling agent",
    )
    parser.add_argument("--model-id", default="vtea", help="Work model id (endpoint=work)")
    parser.add_argument(
        "--omit-answers", action="store_true",
        help="Score answers but store only their length (HR answers may name people)",
    )
    parser.add_argument(
        "--employee-id-env", default="",
        help="Read the employee id from this environment variable (keeps it off the command line)",
    )
    args = parser.parse_args(argv)
    if args.employee_id_env:
        args.employee_id = os.environ.get(args.employee_id_env, "") or args.employee_id

    dataset = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    cases = dataset["cases"]
    if args.only:
        wanted = {c.strip() for c in args.only.split(",") if c.strip()}
        cases = [c for c in cases if c["id"] in wanted]

    health = _http_json(f"{args.base_url.rstrip('/')}/health", timeout=15.0)
    records: list[dict[str, Any]] = []

    for idx, case in enumerate(cases, 1):
        if args.endpoint == "work":
            outcome = run_work_query(
                args.base_url,
                work_payload(case, args.employee_id, args.model_id),
                timeout=args.timeout,
            )
            score = score_case(case, outcome)
            if args.omit_answers:
                outcome["answer"] = f"<omitted {len(outcome['answer'])} chars>"
            records.append({"case": case, "outcome": outcome, "score": score})
            mark = "PASS" if score["passed"] else "FAIL"
            reason = f" ({', '.join(score['failures'])})" if score["failures"] else ""
            print(
                f"[{idx:02d}/{len(cases):02d}] {mark} {case['id']:10s} "
                f"{outcome['total_ms']:7.0f}ms tools={','.join(outcome['tools_used']) or '-'}"
                f"{reason}",
                flush=True,
            )
            if args.pause_seconds > 0 and idx < len(cases):
                time.sleep(args.pause_seconds)
            continue
        sess = _http_json(
            f"{args.base_url.rstrip('/')}/sessions",
            method="POST",
            payload={},
            timeout=15.0,
        )
        payload: dict[str, Any] = {
            "session_id": sess["session_id"],
            "question": case["question"],
            "stream": True,
            "model": "auto",
            "mode": case["mode"],
            "ui_language": case["ui_language"],
            "employee_id": args.employee_id if case["mode"] != "research" else None,
            "conversation_context": [],
        }
        if case["mode"] == "research":
            payload["research_scope"] = case.get("research_scope", "topic")
            payload["research_topic"] = case.get("research_topic")

        outcome = run_stream_query(args.base_url, payload, timeout=args.timeout)
        score = score_case(case, outcome)
        records.append({"case": case, "outcome": outcome, "score": score})

        mark = "PASS" if score["passed"] else "FAIL"
        reason = f" ({', '.join(score['failures'])})" if score["failures"] else ""
        print(
            f"[{idx:02d}/{len(cases):02d}] {mark} {case['id']:10s} "
            f"{outcome['total_ms']:7.0f}ms scope={outcome['answer_scope'] or '-':12s}"
            f"{reason}",
            flush=True,
        )
        if args.pause_seconds > 0 and idx < len(cases):
            time.sleep(args.pause_seconds)

    summary = summarize_results(records)
    report = {
        "config_label": args.config_label,
        "dataset_version": dataset.get("version"),
        "base_url": args.base_url,
        "ran_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "health_snapshot": {
            "status": health.get("status"),
            "mkac_chunks": health.get("mkac_chunks"),
            "employees": (health.get("employee_directory") or {}).get("employees"),
            "mes_lots": (health.get("mes_database") or {}).get("lots"),
            "wms_state": (health.get("mes_wms_database") or {}).get("state"),
        },
        "summary": summary,
        "records": records,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"\nSUMMARY [{args.config_label}]: {summary['passed']}/{summary['total']} "
        f"({summary['pass_rate']*100:.1f}%), median={summary['latency_ms']['median']}ms, "
        f"p95={summary['latency_ms']['p95']}ms, shortcuts={summary['shortcuts_hit']}, "
        f"ja_drift={summary['ja_chinese_drift']}, ja_meta={summary['ja_meta_leaks']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
