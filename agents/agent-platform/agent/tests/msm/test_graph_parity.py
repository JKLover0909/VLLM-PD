"""Hai engine phải gửi tới LLM đúng cùng một chuỗi request cho mọi kịch bản."""
import json

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from conftest import MID, MID2, _tables
from fakes import FakeClient, FakeLLM, StubKB
from domain.msm import actions, rules as domain
from domain.msm.agent import Agent
from domain.msm.graph.build import build_graph
from domain.msm.graph.state import Ctx, load_tb
from domain.msm.tools import Toolbox
from domain.msm import toolbox

TEXT = "Chuyển máy AGENT-T01 sang Scrap"
ASK = ("Để thêm một thiết bị mới, tôi cần bạn cung cấp các thông tin sau:\n"
       "- **machine_id**: Mã máy (bắt buộc)\n- **machine_name**: Tên thiết bị")
ASK_STATUS = ("Để kiểm tra tình trạng, bạn vui lòng cung cấp các thông tin sau:\n- **machine_id**: Mã máy")


def _answer(content):
    return {"content": content, "tool_calls": []}


def _tool(cid, name, **args):
    return {"content": "", "tool_calls": [{"id": cid, "type": "function",
            "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}}]}


CERT = {"certificate_no": "C-1", "calibration_unit": "VMI", "machine_id": MID, "instrument": "Thước",
        "model": "X", "serial": "S", "calibration_date": "2026-10-15", "next_due_date": "2027-05-15",
        "result": "PASS", "result_text": "Đạt"}
UPLOAD = {"name": "cert.png", "url": "u1", "mime": "image/png", "data": b"\x89PNG-fake"}


def _vision():
    return _answer(json.dumps(CERT, ensure_ascii=False))


def _scenario(name):
    fake = _answer("Đã soạn thao tác chuyển máy, chờ người dùng xác nhận.")
    if name == "read_then_answer":
        return {"turns": ["Cho tôi thông tin máy AGENT-T01"], "script": [
            _tool("c1", "get_machine_detail", machine_id=MID),
            _answer("Máy AGENT-T01 đang hiệu chuẩn, hạn 01/12/2026.")]}
    if name == "nudge":
        return {"turns": ["Danh sách máy quá hạn"], "script": [
            _answer("Tôi nghĩ không có máy nào quá hạn."),
            _tool("c1", "get_overview"),
            _answer("Có 2 thiết bị trong hệ thống.")]}
    if name == "fake_then_fallback":
        return {"turns": [TEXT], "script": [fake, fake, fake, fake]}
    if name == "fake_then_recover":
        return {"turns": [TEXT], "script": [
            fake, fake,
            _tool("c1", "propose_change_status", machine_id=MID, status="Scrap"),
            _answer("Đã soạn thao tác chuyển máy sang Scrap.")]}
    if name == "claim_fix":
        return {"turns": [TEXT], "script": [
            _tool("c1", "propose_judge", machine_id=MID2, effective="Y"),
            _answer("Đã soạn thao tác phán định.")]}
    if name == "upload_read_only":
        return {"turns": ["Chứng chỉ này ghi gì?"], "uploads": [UPLOAD], "script": [
            _vision(), _answer("Chứng chỉ ghi ĐẠT.")]}
    if name == "upload_cert_write":
        return {"turns": ["Nhập theo chứng chỉ cho máy AGENT-T01"], "uploads": [UPLOAD], "script": [
            _vision(), fake, fake]}
    if name == "max_steps":
        return {"turns": ["Xem tổng quan"], "script": [
            _tool(f"c{i}", "get_overview") for i in range(1, 9)]}
    if name == "two_turns_history":
        return {"turns": ["Thông tin máy AGENT-T01", "Máy đó có quá hạn không?"], "script": [
            _tool("c1", "get_machine_detail", machine_id=MID),
            _answer("Máy AGENT-T01 đang hiệu chuẩn."),
            _tool("c2", "get_machine_detail", machine_id=MID),
            _answer("Máy AGENT-T01 chưa quá hạn.")]}
    if name == "ask_missing_fields":
        return {"turns": ["cho tôi biết tình trạng"],
                "script": [_answer(ASK_STATUS)]}
    if name == "followup_nudge":
        return {"turns": ["Kế hoạch hiệu chuẩn tháng này", "tháng trước thì sao"], "script": [
            _tool("c1", "get_calibration_plan", month="2026-11"),
            _answer("Kế hoạch hiệu chuẩn tháng 11/2026 gồm 2 máy:\n- AGENT-T01"),
            _answer("Kế hoạch hiệu chuẩn tháng 10/2026 (tháng trước) gồm 1 máy:"),
            _tool("c2", "get_calibration_plan", month="2026-10"),
            _answer("Tháng 10/2026 không có máy nào trong kế hoạch hiệu chuẩn.")]}
    if name in ("docs_where", "docs_where_linked"):
        hit = {"id": "trace-diagram-capability", "topic": "trace-diagram-capability", "source": "topics/x.md",
               "section": "Sơ đồ dẫn chuẩn > Truy cập", "text": "Vào menu Sơ đồ dẫn chuẩn.", "chat": "none",
               "url": "/app/msm-machine/msm-calib-trace-diagram", "aliases": [], "score": 5.0, "coverage": 1.0,
               "matched": 3}
        sc = {"turns": ["Sơ đồ dẫn chuẩn ở đâu"], "kb_hits": [hit],
              "script": [_answer("Vào menu Sơ đồ dẫn chuẩn.")]}
        return {**sc, "machine_id": MID} if name == "docs_where_linked" else sc
    raise KeyError(name)


@pytest.fixture(autouse=True)
def _audit(monkeypatch):
    calls = []
    monkeypatch.setattr(toolbox, "audit", lambda user, pa, res: calls.append((user, pa, res)))
    return calls


@pytest.fixture
def id_seq(monkeypatch):
    def reset():
        n = [0]

        def nid():
            n[0] += 1
            return f"a{n[0]}"

        monkeypatch.setattr(actions, "new_id", nid)

    return reset


def _new_run(client, tb, llm, kb=None):
    return {"client": client, "tb": tb, "llm": llm, "calls": llm.calls, "writes": client.writes, "kb": kb}


def _run_legacy(script, turns, uploads=None, kb=None, machine_id=None):
    client = FakeClient(_tables(), username="admin")
    tb = Toolbox(client, kb=kb if kb is not None else object())
    llm = FakeLLM(script)
    for u in uploads or []:
        tb.add_upload(u["name"], u["url"], u["data"], u["mime"])
    ag = Agent(tb, llm=llm)
    texts = [f"[Màn hình hiện tại: ? — máy đang mở: {machine_id}]\n{t}" if machine_id else t for t in turns]
    outs = [{"answer": o["answer"], "tool_calls": o["tool_calls"], "pending_ids": o["pending_ids"]}
            for o in (ag.ask(t) for t in texts)]
    return {**_new_run(client, tb, llm, kb), "ag": ag, "outs": outs, "history": list(ag.history)}


def _run_graph(script, turns, uploads, tmp_path, kb=None, machine_id=None):
    client = FakeClient(_tables(), username="admin")
    tb = Toolbox(client, kb=kb if kb is not None else object())
    llm = FakeLLM(script)
    graph = build_graph(InMemorySaver())
    cfg = {"configurable": {"thread_id": "t"}, "recursion_limit": 80}
    if uploads:
        tmp_path.mkdir(parents=True, exist_ok=True)
        seeded = []
        for i, u in enumerate(uploads):
            path = tmp_path / f"u{i}.bin"
            path.write_bytes(u["data"])
            seeded.append({"name": u["name"], "url": u["url"], "mime": u["mime"],
                           "age": 0, "path": str(path)})
        graph.update_state(cfg, {"uploads": seeded}, as_node="answer")
    outs = []
    for text in turns:
        inp = {"type": "ask", "text": text}
        if machine_id:
            inp["machine_id"] = machine_id
        st = _graph_call({"graph": graph, "cfg": cfg, "tb": tb, "llm": llm}, inp)
        outs.append({"answer": st["answer"], "tool_calls": st["calls"], "pending_ids": st["pending_ids"]})
    return {**_new_run(client, tb, llm, kb), "graph": graph, "cfg": cfg, "outs": outs,
            "history": list(graph.get_state(cfg).values.get("history") or [])}


def _graph_call(run, inp):
    load_tb(run["tb"], run["graph"].get_state(run["cfg"]).values)
    run["tb"].llm = run["llm"]
    return run["graph"].invoke({"input": inp}, config=run["cfg"],
                               context=Ctx(run["tb"], run["llm"]), durability="exit")


def _both(name, tmp_path, id_seq):
    sc = _scenario(name)
    id_seq()
    legacy = _run_legacy(sc["script"], sc["turns"], sc.get("uploads"),
                         kb=StubKB(sc["kb_hits"]) if "kb_hits" in sc else None,
                         machine_id=sc.get("machine_id"))
    id_seq()
    graph = _run_graph(sc["script"], sc["turns"], sc.get("uploads"), tmp_path / name,
                       kb=StubKB(sc["kb_hits"]) if "kb_hits" in sc else None,
                       machine_id=sc.get("machine_id"))
    return legacy, graph


def _view(run):
    return {"calls": run["calls"], "writes": run["writes"], "history": run["history"],
            "outs": [{"answer": o["answer"], "tools": [c["tool"] for c in o["tool_calls"]],
                      "pending_ids": o["pending_ids"]} for o in run["outs"]]}


@pytest.mark.parametrize("name", ["read_then_answer", "nudge", "fake_then_fallback", "fake_then_recover",
                                  "claim_fix", "upload_read_only", "upload_cert_write", "max_steps",
                                  "two_turns_history", "ask_missing_fields", "followup_nudge",
                                  "docs_where", "docs_where_linked"])
def test_ask_parity(name, tmp_path, id_seq):
    legacy, graph = _both(name, tmp_path, id_seq)
    assert _view(graph) == _view(legacy)
    if name == "two_turns_history":
        assert "máy đang được nói tới gần nhất là AGENT-T01" in legacy["calls"][2]["messages"][-1]["content"]
    if name == "ask_missing_fields":
        assert len(legacy["calls"]) == len(graph["calls"]) == 1
        assert legacy["outs"][0]["answer"] == graph["outs"][0]["answer"] == ASK_STATUS
    if name == "followup_nudge":
        assert legacy["history"][1]["content"] == "Kế hoạch hiệu chuẩn tháng 11/2026 gồm 2 máy"
        assert [c["tool"] for c in legacy["outs"][1]["tool_calls"]] == ["get_calibration_plan"]
    if name.startswith("docs_where"):
        assert legacy["kb"].queries == graph["kb"].queries == ["Sơ đồ dẫn chuẩn ở đâu"]
        assert legacy["calls"][0]["messages"] == graph["calls"][0]["messages"]
        assert any(m.get("tool_call_id") == "docs0" for m in legacy["calls"][0]["messages"])


def test_confirm_parity(tmp_path, id_seq):
    script = [_tool("c1", "propose_change_status", machine_id=MID, status="Scrap"),
              _answer("Đã soạn thao tác chuyển máy sang Scrap."),
              _answer("Đã chuyển AGENT-T01 sang Scrap.")]
    id_seq()
    legacy = _run_legacy(script, [TEXT])
    aid = legacy["outs"][0]["pending_ids"][0]
    out = legacy["ag"].confirm(aid)

    id_seq()
    graph = _run_graph(script, [TEXT], None, tmp_path / "confirm")
    graph["outs"] = []
    st = _graph_call(graph, {"type": "confirm", "action_id": aid})

    assert st["answer"] == out["answer"]
    assert st["pending_ids"] == out["pending_ids"]
    assert graph["calls"] == legacy["calls"]
    assert graph["writes"] == legacy["writes"]
    assert list(graph["graph"].get_state(graph["cfg"]).values.get("history") or []) == legacy["ag"].history


def test_cancel_removes_pending(tmp_path, id_seq):
    sc = _scenario("fake_then_recover")
    id_seq()
    graph = _run_graph(sc["script"], sc["turns"], None, tmp_path / "cancel")
    aid = graph["outs"][0]["pending_ids"][0]
    n_calls = len(graph["calls"])

    st = _graph_call(graph, {"type": "cancel", "action_id": aid})

    assert st["pending"] == {}
    assert st["result"] == {"ok": True}
    assert graph["writes"] == []
    assert len(graph["calls"]) == n_calls


def test_confirm_changed_does_not_call_llm(tmp_path, id_seq):
    script = [_tool("c1", "propose_judge", machine_id=MID, effective="Y"),
              _answer("Đã soạn thao tác phán định.")]
    id_seq()
    graph = _run_graph(script, [TEXT], None, tmp_path / "changed")
    aid = graph["outs"][0]["pending_ids"][0]
    n_calls = len(graph["calls"])
    graph["client"].tables["MSM_MACHINE_GET_001"][0]["nextDueDate"] = domain.parse_date("2027-06-15")

    st = _graph_call(graph, {"type": "confirm", "action_id": aid})

    assert len(graph["calls"]) == n_calls
    assert st["answer"].startswith("Dữ liệu đã thay đổi")
    assert st["pending_ids"] and st["pending_ids"][0] != aid
    assert st["pending_ids"][0] in st["pending"]
    assert graph["writes"] == []
