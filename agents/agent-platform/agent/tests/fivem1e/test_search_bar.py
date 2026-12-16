"""search_by_field: local filter over the user's already-loaded rows (C11, design rev2)."""
from domain.fivem1e.tools.search_bar import SEARCH_FIELDS, search_by_field
from fivem1e_fakes import REPORTS, FakeClient, make_report


def test_search_by_field_lot_id():
    rows = [dict(row, Lot_Id="L2311-01" if row["Report_Id"].endswith("0119") else "L2402-77")
            for row in REPORTS]
    out = search_by_field(FakeClient(rows=rows), "Lot_Id", "L2311")
    assert out["matched"] == 1
    assert out["reports"][0]["report_id"] == "PCB_5M1E_20251216_0119"
    assert out["returned"] == 1


def test_search_by_field_unknown_field():
    out = search_by_field(FakeClient(), "Password", "x")
    assert out["error"] == "unknown_field"
    assert out["allowed"] == list(SEARCH_FIELDS)
    assert len(SEARCH_FIELDS) == 9


def test_search_by_field_accent_fold():
    out = search_by_field(FakeClient(), "Changes", "thay đổi vật liệu")
    assert out["matched"] == 1
    assert out["reports"][0]["report_id"] == "PCB_5M1E_20260106_0200"


def test_search_by_field_respects_user_rows():
    extra = make_report("PCB_5M1E_20260201_0900", "HB-C04-2602-01", "Máy ép mới", waiting="03")
    rows = [REPORTS[0], extra]
    client = FakeClient(rows=rows)
    out = search_by_field(client, "Changes", "máy ép")
    assert out["matched"] == 1
    assert {row["report_id"] for row in out["reports"]} == {"PCB_5M1E_20260201_0900"}
    assert client.loads == 1  # exactly the user's _load rows, nothing else
