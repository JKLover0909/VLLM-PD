import json

from agent_core.routing import CallSpec, cap_round, exchange, finalize, tool_calls

ALLOWED = frozenset({"count_reports", "list_reports"})


def _call(call_id: str, name: str, args) -> dict:
    raw = args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": raw}}


def test_finalize_drops_tool_not_in_allowed():
    out = finalize([{"tool": "delete_report", "args": {}}, {"tool": "list_reports", "args": {"rank": "A"}}],
                   allowed=ALLOWED, max_calls=3)
    assert out.calls == [CallSpec("list_reports", {"rank": "A"})]
    assert out.rejected == [(CallSpec("delete_report", {}), "not_allowed")]


def test_finalize_dedupes_same_args_any_key_order():
    out = finalize([{"tool": "list_reports", "args": {"rank": "A", "department": "C04"}},
                    {"tool": "list_reports", "args": {"department": "C04", "rank": "A"}}],
                   allowed=ALLOWED, max_calls=3)
    assert len(out.calls) == 1
    assert [reason for _, reason in out.rejected] == ["duplicate"]


def test_finalize_caps_in_input_order():
    specs = [{"tool": "count_reports", "args": {"group_by": g}} for g in ("rank", "drbfm", "department", "change_type")]
    out = finalize(specs, allowed=ALLOWED, max_calls=3)
    assert [c.args["group_by"] for c in out.calls] == ["rank", "drbfm", "department"]
    assert out.rejected == [(CallSpec("count_reports", {"group_by": "change_type"}), "over_cap")]


def test_finalize_reject_reasons_in_trace():
    out = finalize([CallSpec("x", {}), CallSpec("list_reports", {}), CallSpec("list_reports", {}),
                    CallSpec("count_reports", {"group_by": "rank"})], allowed=ALLOWED, max_calls=1)
    assert out.trace() == {
        "planned": [{"tool": "list_reports", "args": {}}],
        "rejected": [["x", "not_allowed"], ["list_reports", "duplicate"], ["count_reports", "over_cap"]],
    }


def test_tool_calls_json_keeps_vietnamese():
    calls = tool_calls([CallSpec("list_reports", {"department": "Ép"})], ["c0"])
    assert calls == [{"id": "c0", "type": "function",
                      "function": {"name": "list_reports", "arguments": '{"department": "Ép"}'}}]


def test_exchange_batched_matches_fivem1e_route_shape():
    specs = [CallSpec("count_reports", {"group_by": "rank"}), CallSpec("count_reports", {"group_by": "drbfm"})]
    ids = ["call_route_0_count_reports", "call_route_1_count_reports"]
    msgs = exchange(specs, ids, ["r0", "r1"], batched=True, with_name=True)
    assert msgs == [
        {"role": "assistant", "content": "", "tool_calls": tool_calls(specs, ids)},
        {"role": "tool", "tool_call_id": ids[0], "name": "count_reports", "content": "r0"},
        {"role": "tool", "tool_call_id": ids[1], "name": "count_reports", "content": "r1"},
    ]


def test_exchange_per_call_matches_msm_plan_shape():
    specs = [CallSpec("get_overview", {}), CallSpec("compare_groups", {"by": "department"})]
    msgs = exchange(specs, ["plan0", "plan1"], ["a", "b"], batched=False, with_name=False)
    assert [m["role"] for m in msgs] == ["assistant", "tool", "assistant", "tool"]
    assert msgs[0] == {"role": "assistant", "content": "", "tool_calls": [
        {"id": "plan0", "type": "function", "function": {"name": "get_overview", "arguments": "{}"}}]}
    assert msgs[1] == {"role": "tool", "tool_call_id": "plan0", "content": "a"}
    assert msgs[3] == {"role": "tool", "tool_call_id": "plan1", "content": "b"}


def test_cap_round_refuses_duplicate_from_earlier_round():
    seen: set[str] = set()
    run, refused = cap_round([_call("a", "list_reports", {"rank": "A"})], seen=seen, limit=6)
    assert len(run) == 1 and refused == []
    run, refused = cap_round([_call("b", "list_reports", {"rank": "A"}), _call("c", "list_reports", {"rank": "B"})],
                             seen=seen, limit=6)
    assert [c["id"] for c in run] == ["c"]
    assert [c["id"] for c in refused] == ["b"]


def test_cap_round_refuses_over_limit_keeps_first_n():
    calls = [_call(f"s{n}", "list_reports", {"waiting_step": f"{n:02d}"}) for n in range(1, 31)]
    seen: set[str] = set()
    run, refused = cap_round(calls, seen=seen, limit=6)
    assert [c["id"] for c in run] == ["s1", "s2", "s3", "s4", "s5", "s6"]
    assert len(refused) == 24
    assert len(seen) == 6


def test_cap_round_bad_json_args_count_as_empty():
    seen: set[str] = set()
    run, refused = cap_round([_call("a", "search_reports", "{not json"), _call("b", "search_reports", {})],
                             seen=seen, limit=6)
    assert [c["id"] for c in run] == ["a"]
    assert [c["id"] for c in refused] == ["b"]
