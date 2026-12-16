"""A1a: code-built table views for 5M1E list tools and the per-turn collector (design D1-D3)."""
import json

from domain.fivem1e import compact, export, views
from domain.fivem1e.reports import summarize
from fivem1e_fakes import REPORTS, make_report


def _rows(n: int, changes: str = "Thay đổi") -> list[dict]:
    return [summarize(make_report(f"PCB_5M1E_20260101_{i:04d}", f"HB-C04-2601-{i:04d}", changes))
            for i in range(n)]


def test_view_rows_equal_compact_max_rows():
    view = views.report_table("Báo cáo", _rows(40), total=40, truncated=False, show=20)
    assert views.VIEW_ROW_LIMIT == compact.MAX_ROWS == 15
    assert len(view["rows"]) == compact.MAX_ROWS
    assert len(views.report_table("Báo cáo", _rows(40), 40, False, show=5)["rows"]) == 5
    assert view["kind"] == "table"
    assert view["columns"] == views.REPORT_COLUMNS
    assert len(views.REPORT_COLUMNS) == 7
    assert view["total"] == 40


def test_view_cells_follow_report_keys_and_blank_step():
    row = summarize(REPORTS[2])                      # PCB_5M1E_20260106_0300: no waiting step
    view = views.report_table("Báo cáo", [row], total=1, truncated=False, show=1)
    assert view["rows"][0] == [
        "PCB_5M1E_20260106_0300", "HB-B02-2601-03", "Tăng tốc độ dây chuyền",
        row["department_name"], row["change_type_name"], "A", "",
    ]
    assert all(isinstance(c, str) for c in view["rows"][0])
    assert view["export_rows"] == view["rows"]
    assert view["note"] is None and view["export_note"] is None


def test_export_null_over_2000_rows():
    assert export.export_rows([["x"]] * 2000) == ([["x"]] * 2000, None)
    rows, note = export.export_rows([["x"]] * 2001)
    assert rows is None
    assert note == export.EXPORT_NOTE
    view = views.report_table("Báo cáo", _rows(2001), total=2001, truncated=False, show=20)
    assert view["export_rows"] is None
    assert view["export_note"] == export.EXPORT_NOTE
    assert len(view["rows"]) == 15


def test_export_null_over_1mb():
    big = [["é" * 600]] * 1000                       # 1200 UTF-8 bytes per cell -> > 1 MB
    assert len(json.dumps(big, ensure_ascii=False).encode("utf-8")) > export.EXPORT_MAX_BYTES
    assert export.export_rows(big) == (None, export.EXPORT_NOTE)
    ok = [["é" * 400]] * 1000                        # ~0.8 MB
    assert export.export_rows(ok) == (ok, None)


def test_truncated_sets_note():
    view = views.report_table("Báo cáo", _rows(3), total=3, truncated=True, show=3)
    assert view["truncated"] is True
    assert view["note"] == views.TRUNCATED_NOTE
    assert "4800" in views.TRUNCATED_NOTE


def test_step_title_names_status():
    assert views.step_title("05", "0") == "Báo cáo chưa tới ở bước 05"
    assert views.step_title("16", "1") == "Báo cáo đang chờ ở bước 16"


def test_collector_caps_total_export_bytes_per_turn():
    part = [["é" * 400]] * 700                       # ~0.56 MB each; two exceed 1 MB together
    view = {"kind": "table", "export_rows": part, "export_note": None}
    box = views.start_turn()
    try:
        views.collect(dict(view))
        views.collect(dict(view))
    finally:
        views.end_turn()
    assert box[0]["export_rows"] == part
    assert box[1]["export_rows"] is None
    assert box[1]["export_note"] == export.EXPORT_NOTE
    views.collect(dict(view))                        # no open turn: ignored
    assert len(box) == 2


# ---- Task 3: list tools build a view from ALL matched rows ----------------------------------

import pytest  # noqa: E402
from langgraph.checkpoint.memory import MemorySaver  # noqa: E402

from domain.fivem1e.compact import compact_result  # noqa: E402
from domain.fivem1e.service import Fivem1eService  # noqa: E402
from domain.fivem1e.tools.lookup import list_reports, list_reports_by_step, search_reports  # noqa: E402
from fivem1e_fakes import FakeClient, ScriptedLLM  # noqa: E402


def _many(n: int) -> list[dict]:
    return [make_report(f"PCB_5M1E_20260101_{i:04d}", f"HB-C04-2601-{i:04d}", "Thay đổi", rank="A")
            for i in range(n)]


def _say(text: str) -> dict:
    return {"content": text, "tool_calls": []}


def test_view_export_all_matched_rows_not_tool_limit():
    client = FakeClient(_many(30))
    for result in (search_reports(client, keyword="", limit=10),
                   list_reports(client, rank="A", limit=20),
                   list_reports_by_step(client, step_id=16, limit=20)):
        view = result["_view"]
        assert len(result["reports"]) < 30
        assert view["total"] == 30
        assert len(view["export_rows"]) == 30
        assert view["export_rows"][0][0] == result["reports"][0]["report_id"]


@pytest.mark.parametrize("limit", [3, 10, 20])
def test_view_rows_equal_rows_the_model_sees(limit):
    client = FakeClient(_many(30))
    for result in (search_reports(client, keyword="", limit=limit),
                   list_reports(client, rank="A", limit=limit),
                   list_reports_by_step(client, step_id=16, limit=limit)):
        seen = compact_result({k: v for k, v in result.items() if k != "_view"})["reports"]
        assert len(result["_view"]["rows"]) == min(len(seen), 15)
        assert [r[0] for r in result["_view"]["rows"]] == [r["report_id"] for r in seen][:15]


def test_list_tools_only_add_view_key():
    client = FakeClient()
    assert set(search_reports(client, keyword="")) == {"matched", "returned", "truncated", "reports", "_view"}
    assert set(list_reports(client, rank="A")) == {"total", "returned", "truncated", "reports", "_view"}
    assert set(list_reports_by_step(client, step_id=16)) == {
        "step_id", "status", "total", "returned", "truncated", "reports", "_view"}


def test_no_view_for_zero_rows():
    client = FakeClient()
    assert "_view" not in search_reports(client, keyword="khong-co-tu-nay")
    assert "_view" not in list_reports(client, rank="Z")
    assert "_view" not in list_reports_by_step(client, step_id=30)


def test_view_carries_truncated_flag_from_load():
    result = list_reports(FakeClient(truncated=True), rank="A")
    assert result["_view"]["truncated"] is True
    assert result["_view"]["note"] == views.TRUNCATED_NOTE


def test_step_view_title_has_status():
    assert list_reports_by_step(FakeClient(), step_id=16)["_view"]["title"] == "Báo cáo đang chờ ở bước 16"
    assert list_reports_by_step(FakeClient(), step_id=20, status="0")["_view"]["title"] == \
        "Báo cáo chưa tới ở bước 20"


def test_two_step_views_share_one_byte_cap():
    """S10 D31 routes two list_reports_by_step calls (status 1 and 0) in one turn."""
    rows = [make_report(f"PCB_5M1E_20260101_{i:04d}", f"HB-C04-2601-{i:04d}", "é" * 200,
                        waiting="05" if i < 1500 else "03") for i in range(3000)]
    svc = Fivem1eService(llm=ScriptedLLM([_say("Có nhiều báo cáo.")]), checkpointer=MemorySaver())
    events = list(svc.ask_stream(FakeClient(rows), "u:d31", "Báo cáo chưa hoàn thành bước 5"))
    got = events[-1]["result"]["views"]
    assert [v["title"] for v in got] == ["Báo cáo đang chờ ở bước 05", "Báo cáo chưa tới ở bước 05"]
    assert len(got[0]["export_rows"]) == 1500
    assert got[1]["export_rows"] is None
    assert got[1]["export_note"] == export.EXPORT_NOTE
    total = sum(len(json.dumps(v["export_rows"], ensure_ascii=False).encode()) for v in got if v["export_rows"])
    assert total <= export.EXPORT_MAX_BYTES


# ---- event-size bound (design 6.1) --------------------------------------------------------

def _sizes(rows: list[dict], monkeypatch, with_views: bool) -> dict:
    if not with_views:
        monkeypatch.setattr(views, "collect", lambda view: None)
    llm = ScriptedLLM([_say("Có 2000 báo cáo hạng A.")])
    svc = Fivem1eService(llm=llm, checkpointer=MemorySaver())
    events = list(svc.ask_stream(FakeClient(rows), "u:size", "Liệt kê báo cáo hạng A"))
    tool_msg = next(m for m in llm.calls[0]["messages"] if m.get("role") == "tool")["content"]
    pick = {e["type"]: e for e in events}
    monkeypatch.undo()
    return {
        "tool_end": len(json.dumps(pick["tool_end"], ensure_ascii=False)),
        "answer": len(json.dumps(pick["answer"], ensure_ascii=False)),
        "done": len(json.dumps(pick["done"], ensure_ascii=False).encode("utf-8")),
        "tool_msg": tool_msg,
        "views": pick["done"]["result"]["views"],
    }


def _rows_4800() -> list[dict]:
    return [make_report(f"PCB_5M1E_20260101_{i:04d}", f"HB-C04-2601-{i:04d}", "x" * 200,
                        rank="A" if i < 2000 else "B") for i in range(4800)]


def test_event_sizes_with_4800_rows(monkeypatch):
    rows = _rows_4800()
    on = _sizes(rows, monkeypatch, with_views=True)
    off = _sizes(rows, monkeypatch, with_views=False)
    assert on["tool_end"] == off["tool_end"]
    assert on["answer"] == off["answer"]
    assert on["tool_msg"] == off["tool_msg"]
    assert off["views"] == []
    assert on["done"] <= 1_200_000
    view = on["views"][0]
    assert view["total"] == 2000
    assert len(view["export_rows"]) == 2000           # at EXPORT_MAX_ROWS: exported
    assert len(view["rows"]) == 15


def test_checkpoint_does_not_grow_with_export(tmp_path, monkeypatch):
    """Real SqliteSaver: a 2000-row export adds nothing to the checkpoint DB (views are never state)."""
    import sqlite3



    rows = [make_report(f"PCB_5M1E_20260101_{i:04d}", f"HB-C04-2601-{i:04d}", "x" * 200,
                        rank="A" if i < 2000 else "B") for i in range(4800)]

    def blob_bytes(db) -> int:
        con = sqlite3.connect(db)
        try:
            n = sum(len(r[0] or b"") for r in con.execute("SELECT checkpoint FROM checkpoints"))
            n += sum(len(r[0] or b"") for r in con.execute("SELECT value FROM writes"))
            text = b"".join((r[0] or b"") for r in con.execute("SELECT checkpoint FROM checkpoints"))
            text += b"".join((r[0] or b"") for r in con.execute("SELECT value FROM writes"))
        finally:
            con.close()
        assert b"export_rows" not in text
        return n

    def turn(db, enabled: bool) -> dict:
        if not enabled:
            monkeypatch.setattr(views, "collect", lambda view: None)
        svc = Fivem1eService(llm=ScriptedLLM([_say("Có 2000 báo cáo hạng A.")]), db_path=db)
        events = list(svc.ask_stream(FakeClient(rows), "u:ckpt", "Liệt kê báo cáo hạng A"))
        monkeypatch.undo()
        return events[-1]

    on_db, off_db = tmp_path / "on.sqlite", tmp_path / "off.sqlite"
    done_on, done_off = turn(on_db, True), turn(off_db, False)
    assert len(done_on["result"]["views"][0]["export_rows"]) == 2000
    assert done_off["result"]["views"] == []
    # Same graph writes; only ids/timestamps differ by a few bytes. The export alone is ~0.5 MB.
    assert abs(blob_bytes(on_db) - blob_bytes(off_db)) < 1000
