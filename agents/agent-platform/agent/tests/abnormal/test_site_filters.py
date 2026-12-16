"""Site-parity filters for search_reports (design D3-D5, task A1)."""
import datetime as dt
from zoneinfo import ZoneInfo

import pytest

import domain.abnormal.tools.lookup as lookup
from domain.abnormal.tools.lookup import search_reports

TZ = ZoneInfo("Asia/Ho_Chi_Minh")
FIXED_NOW = dt.datetime(2026, 11, 28, 10, 30, 0, tzinfo=TZ)


class FakeClient:
    def __init__(self, rows=None, total=None):
        self.rows = rows or []
        self.total = len(self.rows) if total is None else total
        self.calls = []

    def list_reports(self, abnormal="AB_PRODUCT_MKHC", condition=None, limit=16, offset=0):
        self.calls.append(("list", abnormal, dict(condition or {}), limit))
        return self.rows

    def count_reports(self, abnormal="AB_PRODUCT_MKHC", condition=None):
        self.calls.append(("count", abnormal, dict(condition or {})))
        return self.total


@pytest.fixture(autouse=True)
def fixed_now(monkeypatch):
    monkeypatch.setattr(lookup.rules, "now", lambda: FIXED_NOW)


def _row(level="A", **extra):
    row = {"Form_Id": f"Q0202-06-20261128-{len(extra):04d}",
           "Abnormal_Level": level, "Progress": "50%"}
    row.update(extra)
    return row


def test_each_backend_filter_key_reaches_condition():
    fake = FakeClient()
    search_reports(
        fake,
        form_id="Q0202-06-20261128-0001",
        lot_id="000786-01-000",
        product_id="3736-0070",
        process="AOI",
        finder="Cúc",
        owner="Nguyen Van A",
        step="Register",
    )
    cond = fake.calls[0][2]
    assert cond["Form_Id"] == "Q0202-06-20261128-0001"
    assert cond["Lot_Id"] == "000786-01-000"
    assert cond["Product_Id"] == "3736-0070"
    assert cond["Occur_Department"] == "AOI"
    assert cond["Abnormal_Finder"] == "Cúc"
    assert cond["Full_Name"] == "Nguyen Van A"
    assert cond["Step_Name"] == "Register"


def test_free_text_filter_rejects_sql_characters():
    fake = FakeClient()
    out = search_reports(fake, finder="Cúc' OR '1'='1")
    assert out["error"] == "BAD_ARGS"
    assert fake.calls == []


def test_level_exact_and_expansion():
    rows = [_row("S"), _row("S-1"), _row("A"), _row("B-1"), _row("B-2"), _row("C1")]
    only_s = search_reports(FakeClient(rows), level="S")
    assert only_s["total"] == 1
    assert [r["abnormal_level"] for r in only_s["reports"]] == ["S"]

    both_b = search_reports(FakeClient(rows), level="B")
    assert both_b["total"] == 2
    assert {r["abnormal_level"] for r in both_b["reports"]} == {"B-1", "B-2"}

    s_minus_1 = search_reports(FakeClient(rows), level="S-1")
    assert s_minus_1["total"] == 1
    assert [r["abnormal_level"] for r in s_minus_1["reports"]] == ["S-1"]


def test_state_maps_progress_not_status():
    fake = FakeClient()
    search_reports(fake, state="dang_xu_ly")
    cond = fake.calls[0][2]
    assert cond["Progress"] == " <> '100%' "
    assert "Status" not in cond

    fake_done = FakeClient()
    search_reports(fake_done, state="hoan_thanh")
    assert fake_done.calls[0][2]["Progress"] == " = '100%' "

    fake_all = FakeClient()
    search_reports(fake_all, state="tat_ca")
    assert fake_all.calls[0][2]["Progress"] == " LIKE '%%' "


def test_explicit_progress_wins_over_state():
    fake = FakeClient()
    search_reports(fake, progress="56%", state="hoan_thanh")
    assert fake.calls[0][2]["Progress"] == " = '56%' "


def test_invalid_progress_returns_error():
    fake = FakeClient()
    out = search_reports(fake, progress="100%' OR '1'='1")
    assert out["error"] == "BAD_ARGS"
    assert out["field"] == "progress"
    assert fake.calls == []


def test_period_bounds_from_tool_end_at_23_59_59():
    fake = FakeClient()
    search_reports(fake, period="today")
    cond = fake.calls[0][2]
    start = int(dt.datetime(2026, 11, 28, 0, 0, 0, tzinfo=TZ).timestamp())
    end = int(dt.datetime(2026, 11, 28, 23, 59, 59, tzinfo=TZ).timestamp())
    assert cond["fromDate"] == start
    assert cond["toDate"] == end


def test_explicit_dates_override_period():
    fake = FakeClient()
    search_reports(fake, period="this_year", date_from="2026-10-01", date_to="2026-10-31")
    cond = fake.calls[0][2]
    assert cond["fromDate"] == int(dt.datetime(2026, 10, 1, tzinfo=TZ).timestamp())
    assert cond["toDate"] == int(dt.datetime(2026, 10, 31, 23, 59, 59, tzinfo=TZ).timestamp())


def test_true_total_after_client_filter_rows_trimmed():
    rows = [_row("A"), _row("B-1"), _row("A")]
    out = search_reports(FakeClient(rows, total=42), level="A", limit=2)
    assert out["count"] == 2
    assert out["total"] == 2
    assert out["truncated"] is False
    assert len(out["reports"]) == 2


def test_total_is_module_count_when_no_client_filter():
    fake = FakeClient([_row(), _row()], total=42)
    out = search_reports(fake, limit=5)
    assert out["total"] == 42
    assert out["count"] == 2
    assert out["truncated"] is False
    assert "total" in out and "filters" in out


def test_truncated_true_over_fetch_cap():
    out = search_reports(FakeClient([_row("A")], total=150), level="A")
    assert out["truncated"] is True


def test_machine_filters_force_machine_module():
    fake = FakeClient()
    search_reports(fake, machine_id="D202-01", machine_name="CNC")
    kind, abnormal, cond, _limit = fake.calls[0]
    assert kind == "list"
    assert abnormal == "AB_MACHINE_MKHC"
    assert cond["Machine_Id"] == "D202-01"
    assert cond["Machine_Name"] == "CNC"
