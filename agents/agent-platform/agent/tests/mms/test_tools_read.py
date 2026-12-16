"""MMS read tools S2 Tasks 1-3: registry, machines, downtime, OEE/monitor,
PM tasks/completion, work orders and material usage.

No network: S0 FakeViewsSession + S1 MmsViewClient over fixtures.
"""
import copy
import json
import sys
from pathlib import Path

import pytest

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parents[1]))  # agent/ -> import domain.mms
sys.path.insert(0, str(_HERE))  # tests/mms/ -> import fakes

from domain.mms.client import Anchor, MmsViewClient
from fakes import FakeViewsSession

FIX = _HERE / "fixtures"


def _envelopes() -> dict:
    return json.loads((FIX / "envelopes.json").read_text(encoding="utf-8"))


def _anchor_payload() -> dict:
    return json.loads((FIX / "anchor.json").read_text(encoding="utf-8"))


def _client(session=None, envelopes=None):
    if session is None:
        session = FakeViewsSession(
            envelopes=envelopes if envelopes is not None else _envelopes(),
            anchor=_anchor_payload(),
        )
    return MmsViewClient(base_url="http://x", api_key="SECRET", session=session), session


@pytest.fixture
def client():
    c, _session = _client()
    return c


@pytest.fixture
def client_down():
    session = FakeViewsSession(
        envelopes=_envelopes(), anchor=_anchor_payload(), fail_status=503
    )
    c, _ = _client(session=session)
    return c


def test_search_machines_finds_e20101(client):
    from domain.mms.tools.read import search_machines

    r = search_machines(client, query="E201-01")
    assert r["found"] is True
    assert r["total"] >= 1
    assert any(row["machine_id"] == "E201-01" for row in r["rows"])
    assert r["data_as_of"] is not None
    assert r["data_as_of"].startswith("2026-12-08")


def test_search_machines_type_null_preserved(client):
    from domain.mms.tools.read import search_machines

    r = search_machines(client)
    row = next(row for row in r["rows"] if row["machine_id"] == "E201-02")
    assert row["machine_type_name"] is None
    assert row["machine_type_id"] is None


def test_current_state_for_machine(client):
    from domain.mms.tools.read import get_machine_current_state

    r = get_machine_current_state(client, "E201-01")
    assert r["found"] is True
    assert r["rows"][0]["state_code"] == "OPERATING"
    assert r["rows"][0]["state_name"] == "Đang chạy"


def test_downtime_unnamed_error_shows_basis(client):
    from domain.mms.tools.read import get_downtime

    r = get_downtime(client, "E201-01", "2026-12-07", "2026-12-07")
    assert r["found"] is True
    assert "AMBIGUOUS_NAME" in r["rows"][0]["reason"]


def test_downtime_rows_carry_reason_and_minutes(client):
    from domain.mms.tools.read import get_downtime

    r = get_downtime(client, "E201-01", "2026-12-07", "2026-12-07")
    assert r["total"] == 2
    assert r["rows"][0]["total_minutes"] == 10
    assert "AMBIGUOUS_NAME" in r["rows"][0]["reason"]
    assert r["rows"][1]["reason"] == "Overheat"
    assert r["rows"][1]["total_minutes"] == 5


def test_api_down_is_unavailable_not_empty(client_down):
    from domain.mms.tools.read import get_downtime, search_machines

    for r in (
        get_downtime(client_down, "E201-01", "2026-12-07", "2026-12-07"),
        search_machines(client_down),
    ):
        assert r["unavailable"] is True
        assert r["found"] is False
        assert r["total"] == 0
        assert r["rows"] == []
        assert "chưa lấy được" in r["note"]


def test_bad_date_is_clean_error(client):
    from domain.mms.tools.read import get_downtime

    r = get_downtime(client, "E201-01", "07/12/2026", "2026-12-07")
    assert r["found"] is False
    assert r["total"] == 0
    assert r["rows"] == []
    assert "YYYY-MM-DD" in r["note"]
    assert "unavailable" not in r
    assert r["data_as_of"].startswith("2026-12-08")


def test_registry_has_three_tools_and_client_not_in_schema():
    import domain.mms.tools.read  # noqa: F401  (import registers the tools)
    from domain.mms.tools.registry import TOOLS, get_llm_tools_schema

    expected = {"search_machines", "get_machine_current_state", "get_downtime"}
    assert expected.issubset(set(TOOLS))

    schema = {item["function"]["name"]: item["function"] for item in get_llm_tools_schema()}
    for name in expected:
        assert name in schema
        assert "client" not in schema[name]["parameters"].get("properties", {})


def test_search_machines_active_only_wire_format():
    from domain.mms.tools.read import search_machines

    client, session = _client()
    search_machines(client, active_only=True)
    search_machines(client, active_only=False)
    machine_params = [
        params for url, params in session.calls if url.rstrip("/").endswith("/machines")
    ]
    assert [p["active_only"] for p in machine_params] == ["true", "false"]


def test_search_machines_compaction_note_when_truncated():
    from domain.mms.tools.read import search_machines

    envelopes = copy.deepcopy(_envelopes())
    base = envelopes["machines"]["items"][0]
    envelopes["machines"]["items"] = [
        {**base, "machine_id": f"E201-{i:02d}"} for i in range(1, 151)
    ]
    envelopes["machines"]["total"] = 150
    client, _session = _client(envelopes=envelopes)

    r = search_machines(client)
    assert r["found"] is True
    assert r["total"] == 150
    assert len(r["rows"]) == 100
    assert r["note"] == "còn 50 bản ghi chưa hiển thị"


def test_oee_null_quality_keeps_qty(client):
    from domain.mms.tools.read import get_output_and_oee

    r = get_output_and_oee(client, "2026-12-01", "2026-12-08")
    assert r["found"] is True
    row = r["rows"][0]
    assert row["qty"] == 0
    assert row["quality_pct"] is None
    assert "performance_pct" not in row


def test_oee_drops_performance_even_if_present():
    from domain.mms.tools.read import get_output_and_oee

    envelopes = copy.deepcopy(_envelopes())
    envelopes["oee-daily"]["items"][0]["performance_pct"] = 55.0
    envelopes["oee-daily"]["items"][0]["qty"] = 7
    client, _session = _client(envelopes=envelopes)

    r = get_output_and_oee(client, "2026-12-01", "2026-12-08")
    assert r["found"] is True
    assert all("performance_pct" not in row for row in r["rows"])
    # An existing qty wins over output_qty; original keys are kept.
    assert r["rows"][0]["qty"] == 7
    assert r["rows"][0]["output_qty"] == 0


def test_availability_includes_coverage(client):
    from domain.mms.tools.read import get_availability

    r = get_availability(client, "2026-12-01", "2026-12-08")
    assert r["found"] is True
    assert all("coverage_pct" in row for row in r["rows"])
    assert r["rows"][0]["coverage_pct"] == 0.4167


def test_monitor_matches_by_label_vi():
    from domain.mms.tools.read import get_monitor

    client, session = _client()
    # Lowercase substring of the fixture label_vi (case-insensitive match).
    r = get_monitor(client, label="nhiệt độ")
    assert r["found"] is True
    assert r["rows"]
    assert all(row["label_vi"] == "Nhiệt độ buồng sấy" for row in r["rows"])
    latest_params = [
        params
        for url, params in session.calls
        if url.rstrip("/").endswith("/monitor-latest")
    ]
    assert latest_params
    assert latest_params[-1]["command_code"] == "_=LA90 Dryer ActualTemperature"
    # Label resolution must go through the server-side `label=` filter:
    # an unfiltered monitor-points fetch times out on the live server.
    point_params = [
        params
        for url, params in session.calls
        if url.rstrip("/").endswith("/monitor-points")
    ]
    assert point_params
    assert point_params[-1].get("label") == "nhiệt độ"


def test_monitor_label_not_found_and_multiple(client):
    from domain.mms.tools.read import get_monitor

    r = get_monitor(client, label="độ ẩm xyz")
    assert r["found"] is False
    assert r["total"] == 0
    assert r["rows"] == []
    assert r["note"] == "không tìm thấy điểm đo khớp nhãn 'độ ẩm xyz'"
    assert "unavailable" not in r

    # Both fixture labels contain "buồng sấy" -> ambiguous, never guess.
    r = get_monitor(client, label="buồng sấy")
    assert r["found"] is False
    assert r["total"] == 0
    assert r["rows"] == []
    assert "Nhiệt độ buồng sấy" in r["note"]
    assert "Áp suất buồng sấy" in r["note"]
    assert "unavailable" not in r


def test_monitor_label_resolved_via_server_filter():
    from datetime import date, datetime

    from domain.mms.tools.read import get_monitor

    anchor = Anchor(date(2026, 12, 8), datetime(2026, 12, 8, 14, 40, 13), None)

    class LabelFilterClient:
        # Simulates the live API: monitor-points filtered server-side by
        # the `label=` param (case-insensitive substring on label_vi).
        last_anchor = anchor
        seen_label = None

        def get_anchor(self):
            return anchor

        def fetch_all(self, slug, **params):
            raise AssertionError("label resolution must not fetch_all monitor-points")

        def get(self, slug, **params):
            if slug == "monitor-points":
                self.seen_label = params.get("label")
                assert params.get("label") == "độ rung"
                return {
                    "items": [
                        {"command_code": "CMD-PUMP", "label_vi": "Độ rung máy bơm"}
                    ],
                    "total": 1,
                    "page": 1,
                    "page_size": 100,
                    "as_of_date": "2026-12-08",
                }
            assert slug == "monitor-latest", slug
            assert params.get("command_code") == "CMD-PUMP"
            return {
                "items": [{"command_code": "CMD-PUMP", "label_vi": "Độ rung máy bơm"}],
                "total": 1,
                "page": 1,
                "page_size": 500,
                "as_of_date": "2026-12-08",
            }

    client = LabelFilterClient()
    r = get_monitor(client, label="độ rung")
    assert client.seen_label == "độ rung"
    assert r["found"] is True
    assert r["rows"][0]["command_code"] == "CMD-PUMP"


def test_monitor_out_of_spec_only():
    from domain.mms.tools.read import get_monitor

    client, session = _client()
    r = get_monitor(
        client,
        from_date="2026-12-01",
        to_date="2026-12-08",
        label="Nhiệt độ",
        out_of_spec_only=True,
    )
    assert r["found"] is True
    assert r["rows"][0]["out_of_spec_count"] == 3
    slugs = [url.rstrip("/").rsplit("/", 1)[-1] for url, _params in session.calls]
    assert "monitor-out-of-spec" in slugs


def test_monitor_no_target_lists_points(client):
    from domain.mms.tools.read import get_monitor

    r = get_monitor(client)
    assert r["found"] is True
    assert r["total"] == 2
    assert {row["label_vi"] for row in r["rows"]} == {
        "Nhiệt độ buồng sấy",
        "Áp suất buồng sấy",
    }


def test_bad_date_clean_error(client):
    from domain.mms.tools.read import get_output_and_oee

    r = get_output_and_oee(client, "01/12/2026", "2026-12-08")
    assert r["found"] is False
    assert r["total"] == 0
    assert r["rows"] == []
    assert "YYYY-MM-DD" in r["note"]
    assert "unavailable" not in r
    assert r["data_as_of"].startswith("2026-12-08")


def test_completion_carries_basis_and_sorts_asc_none_last():
    from domain.mms.tools.read import get_pm_completion

    envelopes = copy.deepcopy(_envelopes())
    items = envelopes["pm-completion-monthly"]["items"]
    items[1]["completion_ok_pct"] = None
    items.append({**copy.deepcopy(items[0]), "machine_id": "E201-03", "completion_ok_pct": 0.3})
    envelopes["pm-completion-monthly"]["total"] = len(items)
    client, _session = _client(envelopes=envelopes)

    r = get_pm_completion(client, "2026-11")
    assert r["found"] is True
    assert [row["completion_ok_pct"] for row in r["rows"]] == [0.3, 0.7, None]
    assert all(row["basis"] == "STATUS" for row in r["rows"])


def test_pm_completion_bad_month_clean_error():
    from domain.mms.tools.read import get_pm_completion

    client, session = _client()
    for bad in ("2026-13", "11/2026"):
        r = get_pm_completion(client, bad)
        assert r["found"] is False
        assert r["total"] == 0
        assert r["rows"] == []
        assert r["note"] == "tháng không hợp lệ (định dạng YYYY-MM)"
        assert "unavailable" not in r
    assert not [
        url for url, _params in session.calls if url.rstrip("/").endswith("/pm-completion-monthly")
    ]


def test_work_order_unnamed_status_label(client):
    from domain.mms.tools.read import get_work_orders

    r = get_work_orders(client)
    assert r["found"] is True
    row = next(row for row in r["rows"] if row["wo_code"] == "WO-1001")
    assert row["status_name"] == ""
    assert row["status_code"] == 3
    assert row["status_label"] == "mã trạng thái 3 (hệ thống chưa có tên chính thức)"
    named = next(row for row in r["rows"] if row["wo_code"] == "WO-1002")
    assert named["status_label"] == "Đang xử lý"


def test_work_orders_attach_daily_report(client):
    from domain.mms.tools.read import get_work_orders

    client2, session = _client()
    r = get_work_orders(client2)
    assert r["found"] is True
    with_report = next(row for row in r["rows"] if row["wo_code"] == "WO-1001")
    assert with_report["is_daily_report"] is True
    assert with_report["daily_report"]["wo_code"] == "WO-1001"
    assert with_report["daily_report"]["reason"] == "Chờ vật tư"
    # Pinned behaviour: is_daily_report falsy rows carry no daily_report key.
    without = next(row for row in r["rows"] if row["wo_code"] == "WO-1002")
    assert without["is_daily_report"] is False
    assert "daily_report" not in without
    # Per-code fetch, not a bulk page-1 fetch.
    daily_params = [
        params for url, params in session.calls if url.rstrip("/").endswith("/wo-daily-reports")
    ]
    assert daily_params and all(p.get("wo_code") == "WO-1001" for p in daily_params)


def test_work_orders_daily_miss_attaches_none_with_note():
    from domain.mms.tools.read import get_work_orders

    envelopes = copy.deepcopy(_envelopes())
    envelopes["wo-daily-reports"]["items"] = []
    envelopes["wo-daily-reports"]["total"] = 0
    client, _session = _client(envelopes=envelopes)

    r = get_work_orders(client)
    assert r["found"] is True
    with_report = next(row for row in r["rows"] if row["wo_code"] == "WO-1001")
    assert with_report["daily_report"] is None
    assert "chưa kiểm tra được daily report cho một số work order" in r["note"]


def test_work_orders_no_daily_rows_no_daily_fetch_or_note():
    from domain.mms.tools.read import get_work_orders

    envelopes = copy.deepcopy(_envelopes())
    for row in envelopes["work-orders"]["items"]:
        row["is_daily_report"] = False
    del envelopes["wo-daily-reports"]
    client, session = _client(envelopes=envelopes)

    r = get_work_orders(client)
    assert r["found"] is True
    assert all("daily_report" not in row for row in r["rows"])
    assert not r["note"]
    assert not [
        url for url, _params in session.calls if url.rstrip("/").endswith("/wo-daily-reports")
    ]


def test_work_orders_daily_fetch_failure_still_returns():
    from domain.mms.tools.read import get_work_orders

    envelopes = copy.deepcopy(_envelopes())
    del envelopes["wo-daily-reports"]  # unknown slug -> 404 -> unavailable on that fetch only
    client, _session = _client(envelopes=envelopes)

    r = get_work_orders(client)
    assert r["found"] is True
    assert r["total"] == 2
    assert {row["wo_code"] for row in r["rows"]} == {"WO-1001", "WO-1002"}
    with_report = next(row for row in r["rows"] if row["wo_code"] == "WO-1001")
    assert with_report["daily_report"] is None
    assert "chưa kiểm tra được daily report cho một số work order" in r["note"]


def test_pm_tasks_overdue_only_wire():
    from domain.mms.tools.read import get_pm_tasks

    client, session = _client()
    r_true = get_pm_tasks(client, machine_id="E201-01", overdue_only=True)
    r_false = get_pm_tasks(client, machine_id="E201-01", overdue_only=False)
    params_list = [
        params for url, params in session.calls if url.rstrip("/").endswith("/pm-tasks")
    ]
    assert params_list[0]["overdue_only"] == "true"
    assert "overdue_only" not in params_list[1]
    assert r_true["rows"][0]["status_label"] == "Chưa thực hiện"
    assert r_false["rows"][0]["status_label"] == "Chưa thực hiện"


def test_pm_overdue_aggregates_counts_by_machine():
    from domain.mms.tools.read import get_pm_overdue

    envelopes = copy.deepcopy(_envelopes())
    envelopes["pm-overdue"]["items"] = [
        {"machine_id": "E201-01", "week_year": 2026, "week_num": 49, "overdue_task_count": 4},
        {"machine_id": "E201-01", "week_year": 2026, "week_num": 50, "overdue_task_count": 3},
        {"machine_id": "E201-02", "week_year": 2026, "week_num": 50, "overdue_task_count": 2},
    ]
    envelopes["pm-overdue"]["total"] = 3
    client, _session = _client(envelopes=envelopes)

    r = get_pm_overdue(client)
    assert r["found"] is True
    assert r["total"] == 9
    assert r["rows"] == [
        {
            "machine_id": "E201-01",
            "overdue_task_count": 7,
            "week_count": 2,
            "machine_type_name": "Dryer",
        },
        {
            "machine_id": "E201-02",
            "overdue_task_count": 2,
            "week_count": 1,
            "machine_type_name": None,
        },
    ]
    assert "cộng dồn" in r["note"]


def test_pm_overdue_type_lookup_degrades_to_none_on_machines_failure():
    from domain.mms.client import MmsViewUnavailable
    from domain.mms.tools.read import get_pm_overdue

    class _StubClient:
        last_anchor = None

        def get_anchor(self):
            return None

        def fetch_all(self, slug, **params):
            if slug == "machines":
                raise MmsViewUnavailable("machines down")
            assert slug == "pm-overdue"
            return [
                {"machine_id": "E201-01", "overdue_task_count": 4},
                {"machine_id": "E201-02", "overdue_task_count": 2},
            ]

    r = get_pm_overdue(_StubClient())
    assert r["found"] is True
    assert r["total"] == 6
    assert [row["machine_type_name"] for row in r["rows"]] == [None, None]


def test_pm_overdue_params_pass_through_page_size_500():
    from domain.mms.tools.read import get_pm_overdue

    client, session = _client()
    r = get_pm_overdue(
        client, machine_id="E201-01", from_date="2026-12-01", to_date="2026-12-08"
    )
    assert r["found"] is True
    params_list = [
        params for url, params in session.calls if url.rstrip("/").endswith("/pm-overdue")
    ]
    assert params_list
    assert params_list[-1]["machine_id"] == "E201-01"
    assert params_list[-1]["from_date"] == "2026-12-01"
    assert params_list[-1]["to_date"] == "2026-12-08"
    assert params_list[-1]["page_size"] == 500


def test_pm_overdue_empty_is_not_found_no_note():
    from domain.mms.tools.read import get_pm_overdue

    envelopes = copy.deepcopy(_envelopes())
    envelopes["pm-overdue"]["items"] = []
    envelopes["pm-overdue"]["total"] = 0
    client, _session = _client(envelopes=envelopes)

    r = get_pm_overdue(client)
    assert r["found"] is False
    assert r["total"] == 0
    assert r["rows"] == []
    assert r["note"] is None


def test_pm_overdue_unavailable_when_api_down(client_down):
    from domain.mms.tools.read import get_pm_overdue

    r = get_pm_overdue(client_down)
    assert r["unavailable"] is True
    assert r["found"] is False
    assert r["total"] == 0
    assert r["rows"] == []
    assert "chưa lấy được" in r["note"]


def test_pm_overdue_bad_date_clean_error():
    from domain.mms.tools.read import get_pm_overdue

    client, session = _client()
    r = get_pm_overdue(client, from_date="01/12/2026", to_date="2026-12-08")
    assert r["found"] is False
    assert r["total"] == 0
    assert r["rows"] == []
    assert "YYYY-MM-DD" in r["note"]
    assert "unavailable" not in r
    assert not [
        url for url, _params in session.calls if url.rstrip("/").endswith("/pm-overdue")
    ]
    assert not [
        url for url, _params in session.calls if url.rstrip("/").endswith("/machines")
    ]


def test_pm_overdue_description_says_call_once():
    import domain.mms.tools.read  # noqa: F401  (import registers the tools)
    from domain.mms.tools.registry import TOOLS

    assert "một lần cho câu hỏi đếm" in TOOLS["get_pm_overdue"]["description"]


def test_material_usage_groups_per_unit_and_grain_note():
    from domain.mms.tools.read import get_material_usage

    envelopes = copy.deepcopy(_envelopes())
    base = envelopes["material-usage"]["items"][0]
    envelopes["material-usage"]["items"] = [
        {**base, "qty": 2},
        {**base, "qty": "3"},
        {**base, "unit": "box", "item_unit": "box", "qty": 1},
    ]
    envelopes["material-usage"]["total"] = 3
    client, _session = _client(envelopes=envelopes)

    r = get_material_usage(client, "2026-12")
    assert r["found"] is True
    assert r["total"] == 2
    assert r["rows"] == [
        {"material_id": "MAT-001", "material_name": "Filter", "unit": "pcs", "qty": 5.0},
        {"material_id": "MAT-001", "material_name": "Filter", "unit": "box", "qty": 1.0},
    ]
    assert "theo task bảo trì" in r["note"]


def test_material_usage_skips_unparseable_qty_into_note():
    from domain.mms.tools.read import get_material_usage

    envelopes = copy.deepcopy(_envelopes())
    bad = {**envelopes["material-usage"]["items"][0], "qty": "không đọc được"}
    envelopes["material-usage"]["items"] = [bad, envelopes["material-usage"]["items"][0]]
    envelopes["material-usage"]["total"] = 2
    client, _session = _client(envelopes=envelopes)

    r = get_material_usage(client, "2026-12")
    assert r["total"] == 1
    assert r["rows"][0]["qty"] == 2.0
    assert "bỏ qua 1 bản ghi" in r["note"]
    assert "theo task bảo trì" in r["note"]


def test_material_usage_bad_month():
    from domain.mms.tools.read import get_material_usage

    client, session = _client()
    for bad in ("2026-13", "11/2026"):
        r = get_material_usage(client, bad)
        assert r["found"] is False
        assert r["total"] == 0
        assert r["rows"] == []
        assert r["note"] == "tháng không hợp lệ (định dạng YYYY-MM)"
        assert "unavailable" not in r
    assert not [
        url for url, _params in session.calls if url.rstrip("/").endswith("/material-usage")
    ]
