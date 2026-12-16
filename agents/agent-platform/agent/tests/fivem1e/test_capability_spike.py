"""A0 spike harness (offline): pure helpers, case list, and a --fake run that writes nothing."""
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

AGENT_DIR = Path(__file__).resolve().parents[2]
SCRIPT = AGENT_DIR / "eval" / "route_bench" / "run_capability_spike.py"
_spec = importlib.util.spec_from_file_location("run_capability_spike", SCRIPT)
spike = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(spike)          # module level imports only the stdlib
CASES = json.loads((SCRIPT.parent / "spike_cases.json").read_text(encoding="utf-8"))
ALIAS = {"hb-c04-2512-01": "pcb_5m1e_20251216_0119"}


def test_case_counts_match_design():
    assert [len(CASES[k]) for k in ("p1", "p2", "p3")] == [10, 10, 10]
    assert all(len(t["turns"]) == 4 and set(t["turns"]) <= set(CASES["turns"]) for t in CASES["p2"])


def test_p1_cases_are_router_rejected():
    """The code router plans nothing and no follow-up hint fires (context_node would make the model ask back)."""
    from domain.fivem1e.context import with_followup_hint
    from domain.fivem1e.intents import plan_tool_calls
    questions = [c["q"] for c in CASES["p1"]] + [t["q5"] for t in CASES["p2"]]
    assert [q for q in questions if plan_tool_calls(q, [])] == []
    assert [q for q in questions if with_followup_hint(q, []) != (q, False)] == []


def test_plan_match_per_case_bar():
    gold = [["list_reports", {"rank": "A", "drbfm": True}]]
    assert spike.plan_ok([("list_reports", {"rank": "a", "drbfm": "true", "limit": 20})], gold, {})
    assert spike.plan_ok([("list_reports", {"rank": "A", "drbfm": True}), ("lookup_department", {})], gold, {})
    assert not spike.plan_ok([("list_reports", {"rank": "A", "drbfm": True}), ("search_reports", {})], gold, {})
    assert spike.plan_ok([("list_reports", {"rank": "A", "drbfm": True}), ("count_reports", {})], gold, {},
                         ("count_reports",))
    two = [["get_report_detail", {"report_id": "X1"}], ["get_report_detail", {"report_id": "X2"}]]
    assert not spike.plan_ok([("get_report_detail", {"report_id": "X1"})] * 2, two, {})
    ten = {f"c{i}": [True, True, True] for i in range(10)}
    assert spike.plan_bar(ten) == "pass"
    assert spike.plan_bar({**ten, "c0": [False, False, False]}) == "fail"         # any case 0/3
    assert spike.plan_bar({**ten, "c0": [True, False, False]}) == "partial"       # 1/3, total 28/30
    worse = {f"c{i}": [True, True, False] for i in range(10)}                     # 20/30, every case 2/3
    assert spike.plan_bar(worse) == "partial"
    assert spike.plan_bar({**worse, "c0": [True, False, False]}) == "fail"        # 19/30


def test_plan_match_allows_manage_code_for_report_id():
    gold = [["get_report_detail", {"report_id": "PCB_5M1E_20251216_0119"}]]
    assert spike.plan_ok([("get_report_detail", {"report_id": "HB-C04-2512-01"})], gold, ALIAS)
    assert not spike.plan_ok([("get_report_detail", {"report_id": "HB-A01-2601-02"})], gold, ALIAS)
    step = [["list_reports_by_step", {"step_id": 16, "status": "1"}]]
    assert spike.plan_ok([("list_reports_by_step", {"step_id": "16", "status": 1})], step, {})


def test_omitted_default_arg_matches_gold():
    step = [["list_reports_by_step", {"step_id": 16, "status": "1"}]]
    assert spike.plan_ok([("list_reports_by_step", {"step_id": 16})], step, {})
    assert not spike.plan_ok([("list_reports_by_step", {"step_id": 16, "status": "0"})], step, {})


def test_whole_token_numbers_ignore_report_ids_and_dates():
    text = "PCB_5M1E_20251216_0119 (HB-C04-2512-01) chờ bước 16, đã xong 15/30, ngày 2026-01-06T08:29"
    assert spike.whole_numbers(text) == {"16", "15", "30"}


def test_p3_facts_hold_four_numbers_without_dates():
    from fivem1e_fakes import REPORTS
    by_id = {r["Report_Id"]: r for r in REPORTS}
    assert len(spike.whole_numbers(spike.facts_for(by_id["PCB_5M1E_20260106_0300"]))) < 4   # all done: unusable
    for case in CASES["p3"]:
        facts = spike.facts_for(by_id[case["report"]])
        assert len(spike.whole_numbers(facts)) >= spike.MIN_FACT_NUMBERS
        assert "2026" not in spike.whole_numbers(facts)
        assert "release_date" not in facts and "meeting_5m1e" not in facts and "handle_status" not in facts


def test_number_faithful_rejects_invented_number():
    facts = spike.facts_for(__import__("fivem1e_fakes").REPORTS[0])   # 0119: waiting 16, 15 done, 14 not reached
    assert spike.number_faithful("Đang chờ bước 16, đã xong 15/30 bước", facts)
    assert spike.number_faithful("Còn 14/30 bước chưa tới", facts)
    assert not spike.number_faithful("Đã xong 29 bước", facts)
    assert not spike.number_faithful("Đang chờ bước 17", facts)


def test_copy_detector_trigram_jaccard_0_6():
    prior = "báo cáo hạng A gồm PCB_5M1E_20251216_0119 và PCB_5M1E_20260106_0300 đang chờ bước 16"
    assert spike.is_copy(prior + " nhé", [prior])
    assert not spike.is_copy("Không tìm thấy báo cáo tương tự với PCB_5M1E_20260106_0200", [prior])
    assert spike.jaccard("", prior) == 0.0


def test_p2_variant_c_fills_90pct_budget():
    from agent_core.context_budget import estimate_tokens
    from domain.fivem1e import config
    from fivem1e_fakes import FakeClient
    thread = CASES["p2"][0]
    answers = spike.history_answers(FakeClient(), CASES, thread, "c", config.HISTORY_BUDGET_TOKENS)
    questions = [CASES["turns"][k][0] for k in thread["turns"]]
    total = sum(estimate_tokens(x) for x in answers + questions)
    assert total >= 0.9 * config.HISTORY_BUDGET_TOKENS
    assert all(len(a) <= spike.LEN_B for a in spike.history_answers(FakeClient(), CASES, thread, "b", 16000))
    assert all(len(a) >= spike.LEN_A for a in spike.history_answers(FakeClient(), CASES, thread, "a", 16000))


def test_error_records_are_not_counted():
    records = [{"probe": "p1", "id": "p1-01", "run": 1, "ok": True},
               {"probe": "p1", "id": "p1-02", "run": 1, "error": "Timeout"},
               {"probe": "p3", "id": "*", "run": 0, "error": "HTTP 400"}]
    bars = spike.summarize_bars(records)
    assert bars["p1"] == "pass"
    assert bars["p3"] == "not run"
    box = []
    assert not spike.attempt(box, {"probe": "p1", "id": "x", "run": 1}, lambda: 1 / 0)
    assert box[0]["error"].startswith("ZeroDivisionError")


def test_decision_rows_follow_design_table():
    assert spike.decide({"p1": "pass", "p2a": "pass"})[0].startswith("LLM planner")
    assert spike.decide({"p1": "pass", "p2a": "fail", "p2b": "pass"})[0].startswith("LLM plans single turns")
    assert spike.decide({"p1": "fail", "p1j": "pass"})[0].startswith("Hybrid")
    assert spike.decide({"p1": "fail", "p1j": "fail"})[0].startswith("Code planner:")
    assert spike.decide({"p1": "fail"})[0].startswith("Code planner (P1-J not run")
    assert spike.decide({"p1": "fail", "p1j": "not run"})[0].startswith("Code planner (P1-J not run")
    assert spike.decide({}) == ["Code planner (default: probes missing or not run)."]
    assert spike.decide({"p1": "partial"})[0].startswith("Per case")
    assert spike.decide({"p3": "fail"}) == ["Summaries (B1) are code-only text."]


def _snapshot() -> set:
    out = set()
    for folder in (AGENT_DIR / "data", AGENT_DIR / "logs", SCRIPT.parent):
        if folder.exists():
            for path in folder.rglob("*"):
                if path.is_file():
                    out.add((str(path), path.stat().st_mtime_ns))
    return out


def test_spike_fake_run_writes_nothing():
    env = {k: v for k, v in os.environ.items()
           if k not in ("AGENT_DATA_DIR", "AGENT_LOG_DIR", "AGENT_DB", "EMBEDDING_CACHE_DIR")}
    before = _snapshot()
    run = subprocess.run([sys.executable, "-I", "-B", str(SCRIPT), "--runs", "1", "--fake", "--tag", "unit"],
                         capture_output=True, text=True, timeout=120, env=env)
    assert run.returncode == 0, run.stderr[-2000:]
    assert _snapshot() == before
    lines = run.stdout.splitlines()
    assert sum(1 for x in lines if x.startswith("p1 ")) == 10
    assert sum(1 for x in lines if x.startswith("p1j-")) == 20
    assert sum(1 for x in lines if x.startswith("p2")) == 30
    assert all("answer_ok=" in x for x in lines if x.startswith("p2"))
    assert sum(1 for x in lines if x.startswith("p3 ")) == 10
    bars = json.loads(next(x for x in lines if x.startswith("bars ")).removeprefix("bars "))
    assert bars["p1"] == "pass" and bars["p1j"] == "pass"
    assert any(x.startswith("decision: ") for x in lines)
    root = next(x for x in lines if x.startswith("storage=")).split()[0].removeprefix("storage=")
    assert "route_bench_" in root and not Path(root).exists()      # temp dir removed


def test_p1_gold_accepts_either_step_tool():
    gold = next(c["gold"] for c in CASES["p1"] if c["id"] == "p1-05")
    count = ("count_reports", {"group_by": "rank", "waiting_step": "16"})
    assert spike.plan_ok([("list_reports_by_step", {"step_id": 16}), count], gold, {})
    assert spike.plan_ok([("list_reports", {"waiting_step": 16}), count], gold, {})
    assert not spike.plan_ok([("list_reports", {"waiting_step": "12"}), count], gold, {})
    assert not spike.plan_ok([count], gold, {})


def test_p2_answer_gold_matches_fake_data():
    assert all(isinstance(t.get("answer_gold"), dict) and t["answer_gold"] for t in CASES["p2"])   # every thread has a gold
    by_id = {t["id"]: t["answer_gold"] for t in CASES["p2"]}
    assert spike.fake_answer(by_id["p2-08"]).startswith("PCB_5M1E_20260106_0300")    # id upper-cased explicitly
    assert spike.answer_ok("Có 1 báo cáo: PCB_5M1E_20260106_0300 (HB-B02-2601-03).", by_id["p2-08"])
    assert not spike.answer_ok("Có 2 báo cáo: PCB_5M1E_20260106_0300.", by_id["p2-08"])            # 1 missing
    assert not spike.answer_ok("PCB_5M1E_20260106_0300 và PCB_5M1E_20251216_0119", by_id["p2-07"])  # forbidden id
    assert spike.answer_ok("Bộ phận B02 là Tiền xử lý khoan laser.", by_id["p2-05"])
    assert not spike.answer_ok("Đã tra cứu xong.", by_id["p2-05"])
    assert all(spike.answer_ok(spike.fake_answer(g), g) for g in by_id.values())
