#!/usr/bin/env python
"""Throwaway E1 router probe: LLM domain router over data.json questions.

Run: /home/vtea/Projects/MSM-Agent/agent/.venv/bin/python -I run_router.py
Writes results.json next to this file. Never prints API keys.
"""

import concurrent.futures
import json
import math
import os
import re
import sys
import threading
import time
from pathlib import Path

AGENT_DIR = "/home/vtea/Projects/MSM-Agent/agent"
sys.path.insert(0, AGENT_DIR)

from agent_core.config import load_env  # noqa: E402

load_env(Path(AGENT_DIR) / ".env")

import requests  # noqa: E402

ENDPOINT = "http://localhost:20128/v1/chat/completions"
MODEL = "glm/glm-5.3-flash"
TIMEOUT_S = 60
MAX_RETRIES = 2  # retries after the first failed attempt
WORKERS = 4
Z = 1.96

HERE = Path(__file__).resolve().parent
DATA = json.loads((HERE / "data.json").read_text(encoding="utf-8"))
CARDS = DATA["cards"]
QUESTIONS = DATA["questions"]

CONDITIONS = {
    "C2": ["msm", "abnormal"],
    "C4": ["msm", "abnormal", "5m1e", "kho"],
}
DOMAIN_IDS = {"msm", "abnormal", "5m1e", "kho"}

PROGRESS_LOCK = threading.Lock()
_progress_done = 0


def build_system_prompt(cond_id):
    ids = CONDITIONS[cond_id]
    lines = [
        "Bạn là bộ định tuyến (router) câu hỏi cho hệ thống quản lý sản xuất.",
        "Nhiệm vụ: với mỗi câu hỏi của quản lý, chọn đúng MỘT domain dưới đây.",
        "",
        "Các domain khả dụng:",
    ]
    for cid in ids:
        card = CARDS[cid]
        lines.append(f"- id: {cid}")
        lines.append(f"  tóm tắt: {card['summary_vi']}")
        lines.append(f"  thực thể: {', '.join(card['entities'])}")
        for ex in card["examples"]:
            lines.append(f"  ví dụ: {ex}")
    lines += [
        "",
        "Quy tắc trả lời:",
        '- Chỉ trả về DUY NHẤT một đối tượng JSON: {"domain": "<id>"}',
        "- <id> phải là một trong các domain id được liệt kê ở trên.",
        '- Nếu câu hỏi nằm ngoài tất cả các domain: {"domain": "none"}',
        '- Nếu câu hỏi có thể thuộc nhiều hơn một domain được liệt kê, hoặc cần làm rõ thêm: {"domain": "ambiguous"}',
        "- Không viết bất kỳ chữ nào khác ngoài đối tượng JSON.",
    ]
    return "\n".join(lines)


def extract_json_object(text):
    """Return the first JSON object found in text, or None."""
    m = re.search(r"\{[^{}]*\}", text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(0))
        except (json.JSONDecodeError, ValueError):
            pass
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(0))
        except (json.JSONDecodeError, ValueError):
            pass
    return None


def parse_reply(text, allowed):
    obj = extract_json_object(text)
    if obj is None:
        return "parse_error"
    domain = obj.get("domain")
    if isinstance(domain, str) and domain in allowed:
        return domain
    return "parse_error"


def call_llm(messages):
    """One HTTP call with retries. Returns (predicted, latency_s, http_fail_info)."""
    headers = {"Content-Type": "application/json"}
    key = os.environ.get("ROUTER_API_KEY") or os.environ.get("LLM_API_KEY", "")
    if key:
        headers["Authorization"] = f"Bearer {key}"
    payload = {
        "model": MODEL,
        "messages": messages,
        "temperature": 0,
        "max_tokens": 1500,
        "stream": False,
    }
    attempts = 1 + MAX_RETRIES
    last_status = None
    last_body = None
    for attempt in range(attempts):
        t0 = time.monotonic()
        try:
            resp = requests.post(ENDPOINT, headers=headers, json=payload, timeout=TIMEOUT_S)
            latency = time.monotonic() - t0
            if resp.status_code == 200:
                try:
                    body = resp.json()
                except ValueError:
                    body = json.JSONDecoder().raw_decode(resp.text.lstrip())[0]
                content = body["choices"][0]["message"].get("content") or ""
                return content, latency, None
            last_status = resp.status_code
            last_body = resp.text
        except (requests.Timeout, requests.ConnectionError) as exc:
            latency = time.monotonic() - t0
            last_status = f"exc:{type(exc).__name__}"
            last_body = str(exc)
        if attempt < attempts - 1:
            time.sleep(1.0)
    total = latency  # approximate total; good enough for latency stats
    return None, total, (last_status, last_body)


def probe_endpoint():
    """First 5 calls, sequential, no reuse. Abort if all are HTTP errors."""
    sys_prompt = build_system_prompt("C2")
    all_failed = True
    first_status = None
    first_body = None
    for text, _gold in QUESTIONS[:5]:
        content, _lat, err = call_llm(
            [{"role": "system", "content": sys_prompt}, {"role": "user", "content": text}]
        )
        is_http_error = err is not None and isinstance(err[0], int) and err[0] >= 400
        if err is None or not is_http_error:
            all_failed = False
        if err is not None and first_status is None:
            first_status, first_body = err
    if all_failed:
        print(f"ENDPOINT_DOWN status={first_status} body={first_body[:200]!r}")
        sys.exit(2)


def run_task(args):
    global _progress_done
    idx, text, gold, cond_id, run_no = args
    sys_prompt = build_system_prompt(cond_id)
    content, latency, err = call_llm(
        [{"role": "system", "content": sys_prompt}, {"role": "user", "content": text}]
    )
    if err is not None:
        predicted = "error"
    else:
        predicted = parse_reply(content, set(CONDITIONS[cond_id]) | {"none", "ambiguous"})
    with PROGRESS_LOCK:
        _progress_done += 1
        if _progress_done % 40 == 0:
            print(f"progress {_progress_done}/480", file=sys.stderr)
    return {
        "idx": idx,
        "question": text,
        "gold": gold,
        "condition": cond_id,
        "run": run_no,
        "predicted": predicted,
        "latency": round(latency, 3),
    }


def wilson_lower(correct, n, z=Z):
    if n == 0:
        return 0.0
    p = correct / n
    denom = 1 + z * z / n
    centre = p + z * z / (2 * n)
    rad = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (centre - rad) / denom


def percentile(sorted_vals, q):
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = q * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = pos - lo
    return sorted_vals[lo] * (1 - frac) + sorted_vals[hi] * frac


def main():
    probe_endpoint()

    tasks = []
    for idx, (text, gold) in enumerate(QUESTIONS):
        for cond_id in CONDITIONS:
            for run_no in (1, 2):
                tasks.append((idx, text, gold, cond_id, run_no))
    assert len(tasks) == 480, len(tasks)

    t0 = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as pool:
        records = list(pool.map(run_task, tasks))
    wall = time.monotonic() - t0

    # ---- per (condition, gold, run) ----
    print("== Per (condition, gold, run) ==")
    print(f"{'cond':4} {'gold':10} {'run':3} {'n':4} {'ok':4} {'acc':6} {'wilson_lo':9}")
    gold_classes = ["msm", "abnormal", "none", "ambiguous"]
    for cond_id in CONDITIONS:
        for gold in gold_classes:
            for run_no in (1, 2):
                rows = [
                    r for r in records
                    if r["condition"] == cond_id and r["gold"] == gold and r["run"] == run_no
                ]
                n = len(rows)
                ok = sum(1 for r in rows if r["predicted"] == gold)
                acc = ok / n if n else 0.0
                lo = wilson_lower(ok, n)
                print(f"{cond_id:4} {gold:10} {run_no:<3} {n:4} {ok:4} {acc:6.3f} {lo:9.3f}")

    # ---- per condition summary ----
    print()
    print("== Per condition (both runs pooled) ==")
    print(
        f"{'cond':4} {'n':4} {'ok':4} {'acc':6} {'w_lo':6} "
        f"{'amb->dom':8} {'none->dom':9} {'msm<->abn':9} {'parse_err':9} "
        f"{'p50_s':6} {'p95_s':6} {'agree':6}"
    )
    summaries = {}
    for cond_id in CONDITIONS:
        rows = [r for r in records if r["condition"] == cond_id]
        n = len(rows)
        ok = sum(1 for r in rows if r["predicted"] == r["gold"])
        amb_to_dom = sum(
            1 for r in rows if r["gold"] == "ambiguous" and r["predicted"] in DOMAIN_IDS
        )
        none_to_dom = sum(
            1 for r in rows if r["gold"] == "none" and r["predicted"] in DOMAIN_IDS
        )
        msm_abn_conf = sum(
            1 for r in rows
            if (r["gold"] == "msm" and r["predicted"] == "abnormal")
            or (r["gold"] == "abnormal" and r["predicted"] == "msm")
        )
        parse_err = sum(1 for r in rows if r["predicted"] == "parse_error")
        lats = sorted(r["latency"] for r in rows if r["predicted"] != "error")
        p50 = percentile(lats, 0.50)
        p95 = percentile(lats, 0.95)
        by_idx = {}
        for r in rows:
            by_idx.setdefault(r["idx"], {})[r["run"]] = r["predicted"]
        agree_n = 0
        agree_hit = 0
        for idx, runs in by_idx.items():
            if 1 in runs and 2 in runs:
                agree_n += 1
                if runs[1] == runs[2]:
                    agree_hit += 1
        agree = agree_hit / agree_n if agree_n else 0.0
        summaries[cond_id] = {
            "n": n, "ok": ok, "acc": ok / n, "wilson_lo": wilson_lower(ok, n),
            "amb_to_dom": amb_to_dom, "none_to_dom": none_to_dom,
            "msm_abn_conf": msm_abn_conf, "parse_err": parse_err,
            "p50": p50, "p95": p95, "agree": agree,
        }
        print(
            f"{cond_id:4} {n:4} {ok:4} {ok / n:6.3f} {wilson_lower(ok, n):6.3f} "
            f"{amb_to_dom:8} {none_to_dom:9} {msm_abn_conf:9} {parse_err:9} "
            f"{p50:6.2f} {p95:6.2f} {agree:6.3f}"
        )

    # ---- wrong predictions, gold msm/abnormal, up to 8 per condition ----
    print()
    print("== Wrong predictions (gold msm/abnormal, up to 8 per condition) ==")
    wrong_examples = {}
    for cond_id in CONDITIONS:
        picked = []
        for r in records:
            if r["condition"] == cond_id and r["gold"] in ("msm", "abnormal") \
                    and r["predicted"] != r["gold"]:
                picked.append(r)
                if len(picked) == 8:
                    break
        wrong_examples[cond_id] = picked
        if not picked:
            print(f"[{cond_id}] none")
        for r in picked:
            print(f"[{cond_id}] run{r['run']} gold={r['gold']} pred={r['predicted']} :: {r['question']}")

    print()
    print(f"total_calls=480 wall_s={wall:.1f}")

    results = {
        "meta": {
            "endpoint": ENDPOINT,
            "model": MODEL,
            "temperature": 0,
            "conditions": CONDITIONS,
            "total_calls": len(records),
            "wall_s": round(wall, 1),
            "note": DATA.get("note", ""),
        },
        "summaries": summaries,
        "predictions": records,
        "wrong_examples": {
            cid: [
                {k: r[k] for k in ("question", "gold", "run", "predicted")}
                for r in wrong_examples[cid]
            ]
            for cid in CONDITIONS
        },
    }
    out = HERE / "results.json"
    out.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
