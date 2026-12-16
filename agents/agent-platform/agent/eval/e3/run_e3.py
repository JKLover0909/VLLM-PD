#!/usr/bin/env python
"""Throwaway E3 probe: branch A (existing MSM agent, `AgentService.ask`) vs branch B
(generic orchestrator prompt + curated read-only MSM tools, one bounded loop).

Run: .venv/bin/python -I eval/e3/run_e3.py [--smoke] [--model ID] [--runs N]
Live MSM reads only (GET). Writes results_<tag>.json next to this file. Never prints keys.
Gold is computed from raw site rows, not from LLM output.
"""
import argparse
import collections
import concurrent.futures as cf
import json
import math
import os
import re
import sys
import tempfile
import time
from pathlib import Path

AGENT_DIR = "/home/vtea/Projects/MSM-Agent/agent"
sys.path.insert(0, AGENT_DIR)
from agent_core.config import load_env  # noqa: E402

load_env(Path(AGENT_DIR) / ".env")

ap = argparse.ArgumentParser()
ap.add_argument("--smoke", action="store_true")
ap.add_argument("--model", default="")      # router model id, empty = local production LLM
ap.add_argument("--runs", type=int, default=2)
ap.add_argument("--workers", type=int, default=3)
ARGS = ap.parse_args()

import agent_core.config as ac  # noqa: E402

if ARGS.model:
    ac.LLM_BASE_URL = "http://localhost:20128/v1"
    ac.LLM_MODEL = ARGS.model
    ac.LLM_API_KEY = os.environ["ROUTER_API_KEY"]
    ac.LLM_TIMEOUT_S = 90

from agent_core import llm as llm_mod  # noqa: E402
from agent_core.llm import LLM as _BaseLLM  # noqa: E402


class LLM(_BaseLLM):
    """Probe-only: router needs stream=false and may append extra JSON after the body."""

    def chat(self, messages, tools=None, tool_choice=None):
        if self._cancel_check():
            raise llm_mod.LLMCancelled()
        self._wait_gate()
        try:
            body = {"model": ac.LLM_MODEL, "messages": messages, "temperature": 0.2, "max_tokens": 1500,
                    "stream": False}
            if tools:
                body["tools"] = tools
            r = self.s.post(f"{ac.LLM_BASE_URL}/chat/completions", json=body, timeout=ac.LLM_TIMEOUT_S)
            r.raise_for_status()
            d = json.JSONDecoder().raw_decode(r.text.lstrip())[0]
            return d["choices"][0]["message"]
        finally:
            llm_mod.LLM_GATE.release()


if not ARGS.model:
    LLM = _BaseLLM  # noqa: F811
from agent_core.retrieval.embedding import from_config as embedding_from_config  # noqa: E402
from domain.msm import config  # noqa: E402
from domain.msm.client import MsmClient  # noqa: E402
from domain.msm.kb import KB  # noqa: E402
from domain.msm.service import AgentService  # noqa: E402
from domain.msm.toolbox import Toolbox  # noqa: E402
from domain.msm.tools import registry  # noqa: E402

B_TOOLS = ["get_overview", "search_machines", "get_machine_detail", "get_calibration_plan",
           "get_msa_plan", "get_daily_digest", "find_person", "get_alert_recipients",
           "get_stuck_items", "compare_groups", "list_departments", "search_docs"]  # 12, read only
B_SYSTEM = ("Bạn là trợ lý điều phối của nhà máy. Domain đang hỏi: MSM, quản lý thiết bị đo và hiệu chuẩn "
            "(danh sách máy, hạn hiệu chuẩn, phán định, MSA, người phụ trách PIC). "
            "Số liệu chỉ lấy từ tool, không bịa. Trả lời ngắn gọn bằng tiếng Việt.")
B_MAX_STEPS = 8


def build_questions(rows, tb):
    qs = []   # (id, text, gold list[str], kind)

    def add(qid, texts, gold, kind):
        for i, t in enumerate(texts):
            qs.append((f"{qid}.{i}", t, [str(g) for g in gold], kind))

    add("total", ["Hiện có tổng cộng bao nhiêu thiết bị đo trong hệ thống?", "Tổng số máy đang quản lý là bao nhiêu?"],
        [len(rows)], "count")
    for st in ("Active", "Scrap", "Unused"):
        n = sum(1 for r in rows if r.get("status") == st)
        add(f"st-{st}", [f"Có bao nhiêu máy ở trạng thái {st}?"], [n], "count")
    n = sum(1 for r in rows if r.get("isMsa") == "Y")
    add("msa", ["Bao nhiêu máy thuộc diện MSA?", "Số thiết bị phải làm MSA là bao nhiêu?"], [n], "count")
    dep = collections.Counter(r.get("departmentId") for r in rows)
    for d, n in dep.most_common(5):
        add(f"dep-{d}", [f"Bộ phận {d} đang có bao nhiêu máy?"], [n], "count")
    pic = collections.Counter(r.get("pic") for r in rows if re.fullmatch(r"\d+", str(r.get("pic") or "")))
    for p, n in pic.most_common(4):
        add(f"pic-{p}", [f"Nhân viên mã {p} đang phụ trách bao nhiêu máy?"], [n], "count")
    ov = tb.call("get_overview", {})["by_display_status"]
    add("ov-overdue", ["Hiện có bao nhiêu máy đang quá hạn hiệu chuẩn?", "Số máy Overdue hôm nay là bao nhiêu?"],
        [ov["Overdue"]], "count")
    add("ov-inprog", ["Bao nhiêu máy đang trong quá trình hiệu chuẩn?"], [ov["In progress"]], "count")
    add("ov-noneed", ["Bao nhiêu máy không cần hiệu chuẩn?"], [ov["No need calibration"]], "count")
    stuck = tb.call("get_stuck_items", {})
    add("stuck", ["Có bao nhiêu hạng mục đang bị kẹt?", "Hiện có mấy máy kẹt ở một bước xử lý nào đó?"],
        [stuck["count"]], "count")
    add("dept-count", ["Hệ thống có bao nhiêu bộ phận?"], [tb.call("list_departments", {})["count"]], "count")
    picked = [r for r in rows if r.get("serialNumber") and r.get("inspectCycle")][:6]
    for r in picked:
        mid = r["machineId"]
        add(f"serial-{mid}", [f"Số serial của máy {mid} là gì?"], [r["serialNumber"]], "text")
        add(f"cycle-{mid}", [f"Chu kỳ hiệu chuẩn của máy {mid} là bao nhiêu tháng?"], [r["inspectCycle"]], "count")
        det = tb.call("get_machine_detail", {"machine_id": mid})
        if det.get("found"):
            add(f"late-{mid}", [f"Máy {mid} còn bao nhiêu ngày đến hạn hiệu chuẩn (số âm nếu đã quá hạn)?"],
                [det["machine"]["daysLeft"]], "count")
    return qs


def has_gold(answer, gold):
    for g in gold:
        pat = r"(?<![\d.,])" + re.escape(g.lstrip("-")) + r"(?![\d])" if re.fullmatch(r"-?\d+", g) else re.escape(g)
        if not re.search(pat, answer or "", re.IGNORECASE):
            return False
    return True


def run_a(svc, client, qid, text, run):
    tid = f"e3a:{qid}:{run}"
    svc.reset(tid)
    t0 = time.perf_counter()
    try:
        out = svc.ask(client, tid, text)
        return out.get("answer", ""), [c["tool"] for c in out.get("tool_calls", [])], time.perf_counter() - t0, None
    except Exception as e:  # noqa: BLE001
        return "", [], time.perf_counter() - t0, f"{type(e).__name__}: {str(e)[:120]}"


def run_b(client, kb, qid, text, run):
    tb = Toolbox(client, kb)
    llm = LLM()
    schemas = [s for s in registry.schemas(("read",)) if s["function"]["name"] in B_TOOLS]
    msgs = [{"role": "system", "content": B_SYSTEM}, {"role": "user", "content": text}]
    tools, t0 = [], time.perf_counter()
    try:
        for _ in range(B_MAX_STEPS):
            m = llm.chat(msgs, schemas)
            calls = m.get("tool_calls") or []
            if not calls:
                return (m.get("content") or "").strip(), tools, time.perf_counter() - t0, None
            msgs.append({"role": "assistant", "content": m.get("content") or "", "tool_calls": calls})
            for c in calls:
                name = c["function"]["name"]
                try:
                    args = json.loads(c["function"].get("arguments") or "{}")
                except json.JSONDecodeError:
                    args = {}
                tools.append(name)
                out = tb.call(name, args) if name in B_TOOLS else {"error": "BAD_ARGS", "message": "tool not allowed"}
                msgs.append({"role": "tool", "tool_call_id": c.get("id", ""),
                             "content": json.dumps(out, ensure_ascii=False, default=str)[:12000]})
        return "", tools, time.perf_counter() - t0, "step_limit"
    except Exception as e:  # noqa: BLE001
        return "", tools, time.perf_counter() - t0, f"{type(e).__name__}: {str(e)[:120]}"


def wilson_lo(k, n, z=1.96):
    if not n:
        return 0.0
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    r = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - r) / d


def pct(v, q):
    v = sorted(v)
    return v[min(len(v) - 1, int(round(q * (len(v) - 1))))] if v else 0.0


def main():
    admin = MsmClient(config.MSM_USER, config.MSM_PASSWORD)
    admin.signin()
    rows = admin.rows("MSM_MACHINE_GET_001", {})
    kb = KB(embedding_provider=embedding_from_config())
    qs = build_questions(rows, Toolbox(admin, kb))
    if ARGS.smoke:
        qs = qs[:2]
    tmp = Path(tempfile.mkdtemp(prefix="e3_")) / "threads.sqlite"
    svc = AgentService(db_path=tmp, kb=kb, llm_factory=LLM)
    tasks = [(b, q, r) for q in qs for r in range(1, ARGS.runs + 1) for b in ("A", "B")]
    print(f"questions={len(qs)} tasks={len(tasks)} model={ARGS.model or config.LLM_MODEL}", flush=True)

    def work(t):
        b, q, r = t
        fn = (lambda: run_a(svc, admin, q[0], q[1], r)) if b == "A" else (lambda: run_b(admin, kb, q[0], q[1], r))
        ans, tools, secs, err = fn()
        return {"branch": b, "qid": q[0], "q": q[1], "gold": q[2], "kind": q[3], "run": r, "answer": ans,
                "tools": tools, "secs": round(secs, 2), "error": err, "ok": has_gold(ans, q[2]) and not err}

    recs = []
    with cf.ThreadPoolExecutor(max_workers=ARGS.workers) as ex:
        for i, rec in enumerate(ex.map(work, tasks), 1):
            recs.append(rec)
            if i % 20 == 0:
                print(f"progress {i}/{len(tasks)}", flush=True)
    summ = {}
    for b in ("A", "B"):
        rs = [r for r in recs if r["branch"] == b]
        k = sum(r["ok"] for r in rs)
        summ[b] = {"n": len(rs), "ok": k, "acc": round(k / len(rs), 3), "wilson_lo": round(wilson_lo(k, len(rs)), 3),
                   "errors": sum(1 for r in rs if r["error"]),
                   "p50_s": round(pct([r["secs"] for r in rs], .5), 1), "p95_s": round(pct([r["secs"] for r in rs], .95), 1),
                   "avg_tools": round(sum(len(r["tools"]) for r in rs) / len(rs), 2)}
    print(json.dumps(summ, indent=1))
    tag = (ARGS.model.replace("/", "_") or "local") + ("_smoke" if ARGS.smoke else "")
    out = Path(__file__).resolve().parent / f"results_{tag}.json"
    out.write_text(json.dumps({"model": ARGS.model or config.LLM_MODEL, "summary": summ, "records": recs},
                              ensure_ascii=False, indent=1), encoding="utf-8")
    print("saved", out)


if __name__ == "__main__":
    main()
