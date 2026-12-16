#!/usr/bin/env python
"""A0 capability spike: can the local LLM plan tools, keep planning in long threads, and write faithful JSON?

Run from agent/:  .venv/bin/python -I eval/route_bench/run_capability_spike.py --runs 3 --tag a0
Design: docs/superpowers/designs/2026-11-24-agent-capabilities-design.md section 4 (probes, bars, decision table).
5M1E data = unit-test fakes (tests/fivem1e/fivem1e_fakes.py REPORTS): no credentials, fixed gold.
Live LLM = production config (domain.fivem1e.llm.LLMClient, FIVEM1E_LLM_BASE_URL / LLM_BASE_URL from agent/.env).
--fake swaps the LLM for a gold-answering fake (no network) to test the script; --fake writes nothing.
Writes results_spike_<tag>.json next to this file (git-ignored). Storage goes to one fresh temp dir (isolate()).
Module level imports only the stdlib: tests load the pure helpers without touching agent storage.
"""
import argparse
import importlib.util
import json
import math
import os
import re
import shutil
import sys
import unicodedata
from pathlib import Path

AGENT_DIR = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
CASES = HERE / "spike_cases.json"

REPORT_ID_RE = re.compile(r"PCB_5M1E_\d{8}_\d{4}")
MANAGE_CODE_RE = re.compile(r"[A-Z]{2}-[A-Z]\d{2}-\d{4}-\d{2}")
DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2})?)?")
WHOLE_NUMBER_RE = re.compile(r"(?<![\w.-])\d+(?![\w.-])")      # "15/30" gives 15 and 30
MIN_FACT_NUMBERS = 4
FACT_DROP = ("release_date", "meeting_5m1e", "handle_status")    # numbers here are dates/codes, not facts
DEFAULTS = {"list_reports_by_step": {"status": "1"}}              # an omitted default equals its default
LIVE_TIMEOUT_S = "300"                                            # FIVEM1E_LLM_TIMEOUT_S for live runs
COPY_JACCARD = 0.6
VARIANTS = ("a", "b", "c")
LEN_A = 1300          # s9a2 median answer length (results_fivem1e_s9a2.json)
LEN_B = 400           # A1b target
FILL_C = 0.90         # variant (c): turns 1-4 fill >= 90 % of HISTORY_BUDGET_TOKENS


# ---------- pure helpers (unit-tested, stdlib only) ----------

def fold(text) -> str:
    normalized = unicodedata.normalize("NFD", str(text if text is not None else "").casefold())
    return "".join(c for c in normalized if unicodedata.category(c) != "Mn").replace("đ", "d").strip()


def norm_arg(key: str, value, alias: dict) -> str:
    """Compare form of one argument: folded text, bools as true/false, digits without leading zeros,
    a manage code mapped to its report id (``alias``: folded manage code -> folded report id)."""
    if isinstance(value, bool):
        return "true" if value else "false"
    text = fold(value)
    if text.isdigit():
        text = str(int(text))
    if key == "report_id":
        text = alias.get(text, text)
    return text


def call_matches(call: tuple, gold: tuple, alias: dict) -> bool:
    tool, args = call
    gold_tool, gold_args = gold
    args = {**DEFAULTS.get(tool, {}), **args}
    return tool == gold_tool and all(
        k in args and norm_arg(k, args[k], alias) == norm_arg(k, v, alias) for k, v in gold_args.items())


def gold_options(g) -> list:
    """Alternatives of one gold item as tuples: {"any": [...]} -> each; [tool, args] -> itself."""
    return [tuple(x) for x in g["any"]] if isinstance(g, dict) else [tuple(g)]


def plan_ok(calls: list, gold: list, alias: dict, extra: tuple = ()) -> bool:
    """All gold calls present (each matched by a distinct call); no call outside gold tools, ``extra`` or lookup_*."""
    free = list(calls)
    for g in gold:
        hit = next((c for c in free if any(call_matches(c, opt, alias) for opt in gold_options(g))), None)
        if hit is None:
            return False
        free.remove(hit)
    allowed = {opt[0] for g in gold for opt in gold_options(g)} | set(extra)
    return all(c[0] in allowed or c[0].startswith("lookup_") for c in free)


def whole_numbers(text: str) -> set:
    """Whole-number tokens after removing report ids, manage codes and ISO dates/datetimes."""
    text = DATE_RE.sub(" ", MANAGE_CODE_RE.sub(" ", REPORT_ID_RE.sub(" ", text or "")))
    return {str(int(t)) for t in WHOLE_NUMBER_RE.findall(text)}


def answer_ok(answer: str, gold: dict) -> bool:
    """P2 answer correctness: every ``text`` group has an alternative in the folded answer, every
    ``number`` is a whole-number token, and no ``forbid_ids`` entry appears."""
    text = fold(answer)
    return (all(any(fold(alt) in text for alt in group) for group in gold.get("text", ()))
            and set(gold.get("numbers", ())) <= whole_numbers(answer)
            and not any(fold(i) in text for i in gold.get("forbid_ids", ())))


def fake_answer(gold: dict) -> str:
    """--fake only: the first alternative of each text group, then the numbers, joined by "; ".
    Gold alternatives are stored folded (lower case, no accents). An alternative that is a folded
    report id ("pcb_5m1e_20260106_0300") is written upper-cased so REPORT_ID_RE (case-sensitive)
    removes it before whole_numbers() runs; answer_ok() folds the answer, so matching is unaffected."""
    def show(alt: str) -> str:
        return alt.upper() if REPORT_ID_RE.fullmatch(alt.upper()) else alt
    return "; ".join([show(group[0]) for group in gold.get("text", ())] + list(gold.get("numbers", ())))


def number_faithful(output: str, facts: str) -> bool:
    return whole_numbers(output) <= whole_numbers(facts)


def trigrams(text: str) -> set:
    words = re.findall(r"\w+", (text or "").casefold())
    return {tuple(words[i:i + 3]) for i in range(len(words) - 2)}


def jaccard(a: str, b: str) -> float:
    x, y = trigrams(a), trigrams(b)
    return len(x & y) / len(x | y) if x and y else 0.0


def is_copy(answer: str, priors: list) -> bool:
    return any(jaccard(answer, p) >= COPY_JACCARD for p in priors)


def plan_bar(per_case: dict) -> str:
    """per_case: id -> list[bool] (one per run). Bar P1 (design 4.2), scaled to the run count."""
    flat = [x for runs in per_case.values() for x in runs]
    ok, n = sum(flat), len(flat)
    if any(not any(runs) for runs in per_case.values()) or ok < n * 20 / 30:
        return "fail"
    if all(sum(r) >= len(r) * 2 / 3 for r in per_case.values()) and ok >= n * 25 / 30:
        return "pass"
    return "partial"


def p2_bar(per_thread: dict, copies: dict) -> str:
    """per_thread: id -> list[bool]; copies: id -> number of copied answers."""
    flat = [x for runs in per_thread.values() for x in runs]
    ok, n = sum(flat), len(flat)
    if ok < n * 21 / 30 or sum(1 for c in copies.values() if c) >= 2:
        return "fail"
    if ok >= n * 27 / 30 and not any(copies.values()) and all(
            sum(r) >= len(r) * 2 / 3 for r in per_thread.values()):
        return "pass"
    return "partial"


def p3_bar(schema: list, faithful: dict) -> str:
    flat = [x for runs in faithful.values() for x in runs]
    ok, n = sum(flat), len(flat)
    if ok < n * 27 / 30:
        return "fail"
    if all(schema) and ok >= n * 29 / 30 and all(sum(r) >= len(r) * 2 / 3 for r in faithful.values()):
        return "pass"
    return "partial"


def decide(bars: dict) -> list:
    """Rows of design 4.5 that apply. bars: p1, p1j, p2a, p2b, p2c, p3 -> pass/partial/fail; missing or
    "not run" = not run (a probe whose every record errored)."""
    bars = {k: v for k, v in bars.items() if v in ("pass", "partial", "fail")}
    p1, p1j = bars.get("p1"), bars.get("p1j")
    a, b, c = bars.get("p2a"), bars.get("p2b"), bars.get("p2c")
    rows = []
    if p1 == "pass":
        if a == "pass":
            rows.append("LLM planner for multi-part questions; keep routing.finalize/cap_round guards.")
        elif b == "pass":
            rows.append("LLM plans single turns; history length breaks it. A1b required; re-run P2 after A1b.")
        elif a and b:
            rows.append("LLM plans only the first turn; later turns keep code routing + guard (known limit).")
    elif p1 == "fail":
        if p1j == "pass":
            rows.append("Hybrid: grammar JSON plan validated by routing.finalize + per-tool arg check.")
        elif p1j == "fail":
            rows.append("Code planner: extend intents.plan_tool_calls per shape the owner names (Q14).")
        elif p1j is None:
            rows.append("Code planner (P1-J not run; design default): extend intents.plan_tool_calls (Q14).")
    elif p1 == "partial":
        rows.append("Per case: shapes >= 2/3 to the LLM, <= 1/3 to the code planner backlog; rerun after A1b.")
    if c == "fail" and a == "pass" and b == "pass":
        rows.append("Lower FIVEM1E_HISTORY_BUDGET_TOKENS default; measure P2(c) again at 8000.")
    if bars.get("p3"):
        rows.append("Summaries (B1) use grammar JSON." if bars["p3"] == "pass"
                    else "Summaries (B1) are code-only text.")
    return rows or ["Code planner (default: probes missing or not run)."]


def pad(text: str, length: int, filler: str) -> str:
    """Grow ``text`` to ``length`` chars by repeating ``filler`` lines, or cut it to ``length``."""
    if len(text) >= length:
        return text[:length]
    lines = [text]
    while sum(len(x) + 1 for x in lines) < length:
        lines.append(filler)
    return "\n".join(lines)[:length]


# ---------- spike (imports agent code lazily, after isolate()) ----------

PLAN_SCHEMA_NAME = "plan"
SUMMARY_SCHEMA = {"type": "object", "properties": {
    "headline": {"type": "string"},
    "points": {"type": "array", "items": {"type": "string"}, "maxItems": 3}},
    "required": ["headline", "points"]}


def plan_schema(tools: list) -> dict:
    return {"type": "object", "properties": {"steps": {"type": "array", "maxItems": 6, "items": {
        "type": "object", "properties": {"tool": {"type": "string", "enum": tools}, "args": {"type": "object"}},
        "required": ["tool", "args"]}}}, "required": ["steps"]}


def schema_ok_plan(obj) -> bool:
    return (isinstance(obj, dict) and isinstance(obj.get("steps"), list)
            and all(isinstance(s, dict) and isinstance(s.get("tool"), str) and isinstance(s.get("args"), dict)
                    for s in obj["steps"]))


def schema_ok_summary(obj) -> bool:
    return (isinstance(obj, dict) and isinstance(obj.get("headline"), str) and isinstance(obj.get("points"), list)
            and len(obj["points"]) <= 3 and all(isinstance(p, str) for p in obj["points"]))


def parse_json(text: str):
    text = (text or "").strip()
    if text.startswith("```"):
        text = text.strip("`").removeprefix("json").strip()
    try:
        return json.loads(text)
    except Exception:
        return None


def calls_of(message: dict) -> list:
    out = []
    for call in message.get("tool_calls") or []:
        fn = call.get("function") or {}
        raw = fn.get("arguments") or "{}"
        try:
            args = json.loads(raw) if isinstance(raw, str) else dict(raw)
        except Exception:
            args = {}
        out.append((fn.get("name") or "", args if isinstance(args, dict) else {}))
    return out


class Recorder:
    """Wraps an LLM; keeps every response of the current turn (P2 credits only the model's own calls)."""

    def __init__(self, inner):
        self.inner, self.responses = inner, []

    def chat(self, messages, tools=None, tool_choice=None, **kw):
        res = self.inner.chat(messages, tools=tools, tool_choice=tool_choice, **kw)
        self.responses.append(res)
        return res


class LiveJson:
    """Chat call without tools, optional llama-server grammar (response_format json_schema)."""

    def __init__(self, llm):
        self.llm = llm

    def complete(self, messages, schema=None) -> str:
        from domain.fivem1e import config
        body = {"model": self.llm.model, "messages": messages, "temperature": 0.2, "max_tokens": 800,
                "chat_template_kwargs": {"enable_thinking": config.LLM_THINKING}}
        if schema is not None:
            body["response_format"] = {"type": "json_schema", "json_schema": {"name": "out", "schema": schema}}
        r = self.llm.s.post(f"{self.llm.base_url}/chat/completions", json=body, timeout=config.LLM_TIMEOUT_S)
        r.raise_for_status()
        return r.json()["choices"][0]["message"].get("content") or ""


class GoldFake:
    """--fake: answers every probe from the gold in spike_cases.json (tests the script, not the model)."""

    def __init__(self, cases: dict):
        self.p1 = {c["q"]: c["gold"] for c in cases["p1"]}
        self.p2 = {c["q5"]: c["gold"][0] for c in cases["p2"]}
        self.p2_answer = {c["q5"]: c["answer_gold"] for c in cases["p2"]}

    def _gold_for(self, text: str):
        for q, gold in self.p1.items():
            if q in text:
                return [gold_options(g)[0] for g in gold]
        for q, tool in self.p2.items():
            if q in text:
                return [(tool, {"report_id": "PCB_5M1E_20260107_0400"})]
        return []

    def chat(self, messages, tools=None, tool_choice=None, **kw):
        last = messages[-1]
        if last.get("role") == "tool" or not tools:
            for m in messages:
                if m.get("role") != "user":
                    continue
                for q5, gold in self.p2_answer.items():
                    if q5 in (m.get("content") or ""):
                        return {"content": fake_answer(gold), "tool_calls": []}
            return {"content": "Đã tra cứu xong.", "tool_calls": []}
        gold = self._gold_for(last.get("content") or "")
        return {"content": "", "tool_calls": [
            {"id": f"call_fake_{i}", "type": "function",
             "function": {"name": t, "arguments": json.dumps(a, ensure_ascii=False)}}
            for i, (t, a) in enumerate(gold)]}

    def complete(self, messages, schema=None) -> str:
        text = messages[-1]["content"]
        if "Dữ liệu:" in text:
            return json.dumps({"headline": "Báo cáo đang xử lý", "points": ["Tổng 30 bước"]}, ensure_ascii=False)
        return json.dumps({"steps": [{"tool": t, "args": a} for t, a in self._gold_for(text)]}, ensure_ascii=False)


def alias_map(rows) -> dict:
    return {fold(r["Manage_Code"]): fold(r["Report_Id"]) for r in rows}


def facts_for(row) -> str:
    from domain.fivem1e import reports
    d = reports.detail(row)
    p = d.pop("progress")
    d.pop("note", None)
    for key in FACT_DROP:
        d.pop(key, None)
    d["progress"] = {"current_step": p["current_step"], "done": len(p["done_steps"]),
                     "waiting": len(p["waiting_steps"]), "skipped": len(p["skipped_steps"]),
                     "not_reached": len(p["not_reached_steps"]), "total_steps": p["total_steps"]}
    return json.dumps(d, ensure_ascii=False)


def turn_answer(client, turn: list) -> str:
    """Code-built answer for a fixed history turn: the fake tool result as Markdown rows."""
    from domain.fivem1e.tools import TOOLS
    question, tool, args = turn
    result = TOOLS[tool]["fn"](client=client, **args)
    rows = result.get("reports") or result.get("groups") or result.get("similar") or [result.get("report") or result]
    lines = [f"{question}:", "| " + " | ".join(str(k) for k in list(rows[0])[:6]) + " |", "|---|---|---|"]
    lines += ["| " + " | ".join(str(v) for v in list(r.values())[:6]) + " |" for r in rows if isinstance(r, dict)]
    return "\n".join(lines)


def history_answers(client, cases: dict, thread: dict, variant: str, budget: int) -> list:
    from agent_core.context_budget import estimate_tokens
    turns = [cases["turns"][k] for k in thread["turns"]]
    base = [turn_answer(client, t) for t in turns]
    filler = base[0].splitlines()[-1]
    if variant == "a":
        return [pad(a, max(LEN_A, len(a)), filler) for a in base]
    if variant == "b":
        return [a[:LEN_B] for a in base]
    target = math.ceil(FILL_C * budget)
    q_tokens = sum(estimate_tokens(t[0]) for t in turns)
    per_answer = math.ceil((target - q_tokens) / len(turns) * 2.5) + 10   # 2.5 chars per token
    return [pad(a, per_answer, filler) for a in base]


def attempt(records: list, base: dict, fn) -> bool:
    """Run one probe call; on exception store ``{**base, "error"}`` and return False."""
    try:
        records.append({**base, **fn()})
        return True
    except Exception as exc:  # noqa: BLE001
        records.append({**base, "error": repr(exc)[:300]})
        print(f"{base['probe']} {base['id']} run{base['run']} ERROR {repr(exc)[:160]}", flush=True)
        return False


def run_p1(llm, cases, runs, alias, records):
    from domain.fivem1e.prompts import SYSTEM_PROMPT
    from domain.fivem1e.tools import get_llm_tools_schema
    schemas = get_llm_tools_schema()
    for case in cases["p1"]:
        for run in range(1, runs + 1):
            def one():
                res = llm.chat([{"role": "system", "content": SYSTEM_PROMPT},
                                {"role": "user", "content": case["q"]}], tools=schemas)
                calls = calls_of(res)
                return {"calls": calls, "ok": plan_ok(calls, case["gold"], alias, tuple(case.get("extra", ())))}
            if attempt(records, {"probe": "p1", "id": case["id"], "run": run}, one):
                print(f"p1 {case['id']} run{run} ok={records[-1]['ok']}", flush=True)


def run_p1j(js, cases, runs, alias, records):
    from domain.fivem1e.prompts import SYSTEM_PROMPT
    from domain.fivem1e.tools import TOOLS
    catalog = json.dumps([{"name": t["name"], "description": t["description"], "parameters": t["parameters"]}
                          for t in TOOLS.values()], ensure_ascii=False)
    system = (SYSTEM_PROMPT + "\n\nKhông trả lời người dùng. Chỉ trả về JSON "
              '{"steps":[{"tool":"<tên tool>","args":{...}}]} liệt kê mọi lệnh gọi tool cần cho câu hỏi. '
              "Các tool:\n" + catalog)
    schema = plan_schema(list(TOOLS))
    for variant, sch in (("plain", None), ("grammar", schema)):
        for case in cases["p1"]:
            for run in range(1, runs + 1):
                def one():
                    obj = parse_json(js.complete([{"role": "system", "content": system},
                                                  {"role": "user", "content": case["q"]}], sch))
                    good = schema_ok_plan(obj)
                    calls = [(s["tool"], s["args"]) for s in obj["steps"]] if good else []
                    return {"schema": good, "calls": calls,
                            "ok": good and plan_ok(calls, case["gold"], alias, tuple(case.get("extra", ())))}
                if attempt(records, {"probe": f"p1j-{variant}", "id": case["id"], "run": run}, one):
                    print(f"p1j-{variant} {case['id']} run{run} schema={records[-1]['schema']} "
                          f"ok={records[-1]['ok']}", flush=True)


def run_p2(llm, cases, runs, client_cls, records, tag):
    from langgraph.checkpoint.memory import MemorySaver
    from domain.fivem1e import config
    from domain.fivem1e.service import Fivem1eService
    from domain.fivem1e.streaming import step_label
    rec = Recorder(llm)
    for variant in VARIANTS:
        svc = Fivem1eService(llm=rec, checkpointer=MemorySaver())
        for thread in cases["p2"]:
            answers = history_answers(client_cls(), cases, thread, variant, config.HISTORY_BUDGET_TOKENS)
            for run in range(1, runs + 1):
                def one():
                    tid = f"spike:{tag}:{variant}:{thread['id']}:{run}"
                    for key, prior in zip(thread["turns"], answers):
                        question, tool, _ = cases["turns"][key]
                        svc._transcript.append_turn(tid, user_text=question, answer=prior, steps=[step_label(tool)])
                    rec.responses = []
                    answer = ""
                    for event in svc.ask_stream(client_cls(), tid, thread["q5"], views_delivered=True):
                        if event.get("type") == "done":
                            answer = event["result"]["answer"]
                        elif event.get("type") == "error":
                            raise RuntimeError(f"turn error {event.get('code')}")
                    model_tools = {c[0] for r in rec.responses for c in calls_of(r)}
                    copy = is_copy(answer, answers)
                    tools_ok = bool(model_tools & set(thread["gold"]))
                    good = answer_ok(answer, thread["answer_gold"])
                    return {"model_tools": sorted(model_tools), "copy": copy, "answer": answer,
                            "tools_ok": tools_ok, "answer_ok": good,
                            "ok": tools_ok and good and not copy}
                if attempt(records, {"probe": f"p2{variant}", "id": thread["id"], "run": run}, one):
                    r = records[-1]
                    print(f"p2{variant} {thread['id']} run{run} tools={r['model_tools']} copy={r['copy']} "
                          f"answer_ok={r['answer_ok']} ok={r['ok']}", flush=True)


def run_p3(js, cases, runs, rows, records):
    by_id = {r["Report_Id"]: r for r in rows}
    system = ("Bạn tóm tắt một báo cáo 5M1E từ dữ liệu JSON. Chỉ dùng con số có trong dữ liệu. "
              'Trả về JSON {"headline": câu ngắn, "points": tối đa 3 ý}.')
    for case in cases["p3"]:
        facts = facts_for(by_id[case["report"]])
        if len(whole_numbers(facts)) < MIN_FACT_NUMBERS:      # design 4.1: such a case does not count
            records.append({"probe": "p3", "id": case["id"], "run": 0,
                            "error": f"facts hold < {MIN_FACT_NUMBERS} distinct whole numbers"})
            continue
        for run in range(1, runs + 1):
            def one():
                text = js.complete([{"role": "system", "content": system},
                                    {"role": "user", "content": f"{case['q']}\nDữ liệu: {facts}"}], SUMMARY_SCHEMA)
                obj = parse_json(text)
                good = schema_ok_summary(obj)
                out = (obj["headline"] + " " + " ".join(obj["points"])) if good else text
                return {"schema": good, "output": out, "ok": good and number_faithful(out, facts)}
            if attempt(records, {"probe": "p3", "id": case["id"], "run": run}, one):
                print(f"p3 {case['id']} run{run} schema={records[-1]['schema']} ok={records[-1]['ok']}", flush=True)


def summarize_bars(records: list) -> dict:
    """Bars per probe from records without "error"; a probe with records but none usable is "not run"."""
    def per(probe, key="ok"):
        out = {}
        for r in records:
            if r["probe"] == probe and "error" not in r:
                out.setdefault(r["id"], []).append(bool(r[key]))
        return out
    bars = {p: "not run" for p in {r["probe"].replace("p1j-plain", "p1j").replace("p1j-grammar", "p1j")
                                   for r in records}}
    bars.pop("p1j", None)
    if per("p1"):
        bars["p1"] = plan_bar(per("p1"))
    grammar = per("p1j-grammar")
    if grammar:
        bar = plan_bar(grammar)
        schema_all = all(x for v in per("p1j-grammar", "schema").values() for x in v)
        bars["p1j"] = "pass" if bar == "pass" and schema_all else ("fail" if bar == "fail" else "partial")
    for v in VARIANTS:
        threads = per(f"p2{v}")
        if threads:
            copies = {k: sum(c) for k, c in per(f"p2{v}", "copy").items()}
            bars[f"p2{v}"] = p2_bar(threads, copies)
    if per("p3"):
        schema = [x for v in per("p3", "schema").values() for x in v]
        bars["p3"] = p3_bar(schema, per("p3"))
    if any(r["probe"] == "p1j-grammar" for r in records) and "p1j" not in bars:
        bars["p1j"] = "not run"
    return bars


def guarded(fn, probe: str, records: list, *args) -> None:
    """Run one probe; an exception becomes one {"probe","error"} record (never counted in a bar)."""
    try:
        fn(*args)
    except Exception as exc:  # noqa: BLE001 - the spike keeps going and records the failure
        records.append({"probe": probe, "id": "*", "run": 0, "error": repr(exc)[:300]})
        print(f"{probe} ERROR {repr(exc)[:200]}", flush=True)


def load_bench():
    spec = importlib.util.spec_from_file_location("run_route_bench", HERE / "run_route_bench.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--tag", default="local")
    ap.add_argument("--probes", default="p1,p1j,p2,p3")
    ap.add_argument("--fake", action="store_true")
    args = ap.parse_args()
    probes = set(args.probes.split(","))
    root = load_bench().isolate()
    try:
        run(args, probes, root)
    finally:
        if args.fake:
            shutil.rmtree(root, ignore_errors=True)


def run(args, probes: set, root: Path) -> None:
    sys.path.insert(0, str(AGENT_DIR))
    sys.path.insert(0, str(AGENT_DIR / "tests" / "fivem1e"))
    if not args.fake:
        os.environ.setdefault("FIVEM1E_LLM_TIMEOUT_S", LIVE_TIMEOUT_S)   # before domain.fivem1e.config loads
        from agent_core.config import load_env
        load_env(AGENT_DIR / ".env")
    from agent_core import config
    print(f"storage={root} agent_db={config.AGENT_DB}", flush=True)
    from fivem1e_fakes import REPORTS, FakeClient
    cases = json.loads(CASES.read_text(encoding="utf-8"))
    if args.fake:
        llm = js = GoldFake(cases)
    else:
        from domain.fivem1e.llm import LLMClient
        llm = LLMClient()
        js = LiveJson(llm)
    alias = alias_map(REPORTS)
    records: list = []
    path = HERE / f"results_spike_{args.tag}.json"

    def save() -> None:
        """Rewrite the results file after every probe, so a crash keeps what ran."""
        if args.fake:
            return
        bars = summarize_bars(records)
        path.write_text(json.dumps({"bars": bars, "decision": decide(bars), "records": records},
                                   ensure_ascii=False, indent=1), encoding="utf-8")

    steps = (("p1", run_p1, (llm, cases, args.runs, alias, records)),
             ("p1j", run_p1j, (js, cases, args.runs, alias, records)),
             ("p2", run_p2, (llm, cases, args.runs, FakeClient, records, args.tag)),
             ("p3", run_p3, (js, cases, args.runs, REPORTS, records)))
    for name, fn, fn_args in steps:
        if name in probes:
            guarded(fn, name, records, *fn_args)
            save()
    bars = summarize_bars(records)
    print("bars " + json.dumps(bars), flush=True)
    for row in decide(bars):
        print(f"decision: {row}", flush=True)
    if not args.fake:
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
