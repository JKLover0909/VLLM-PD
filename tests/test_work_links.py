"""Offline checks through the Work registry and backend contract only."""

import asyncio
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest

import test_mes_wms_database
from src.api import work_links

# Reuse the real WMS contract (including evidence and capabilities) on tmp_path.
wms_database = test_mes_wms_database.wms_database


def lookup(key, value, *, guest=False, mappings=None, **extra):
    backend = work_links.build_backends(mappings=mappings)["lookup_work_links"]
    args = {"key": key, "value": value, **extra}
    return asyncio.run(backend(args, SimpleNamespace(is_guest=guest)))


@pytest.fixture
def snapshots(tmp_path, monkeypatch, wms_database):
    path = tmp_path / "mes.sqlite"
    schema = Path(__file__).parents[1] / "database" / "schema" / "mes.sql"
    with sqlite3.connect(path) as db:
        db.executescript(schema.read_text(encoding="utf-8"))
        db.execute("INSERT INTO schema_metadata VALUES ('imported_at', '2026-07-29')")
        db.executemany(
            "INSERT INTO lots(source_id, lot_id, product_id) VALUES (?, ?, ?)",
            [(1, "LOT-01", "ITEM-A"), (2, "LOT-MATERIAL", "ITEM-A"),
             (3, "TEST-01", "ITEM-B")],
        )
    with sqlite3.connect(wms_database.db_path) as db:
        db.execute("UPDATE wms_raw_transaction_details SET production_lot_id='LOT-01'")
    monkeypatch.setenv("MES_DATABASE_ENABLED", "true")
    monkeypatch.setenv("MES_DATABASE_PATH", str(path))
    monkeypatch.setenv("MES_WMS_DATABASE_ENABLED", "true")
    monkeypatch.setenv("MES_WMS_DATABASE_PATH", str(wms_database.db_path))
    return wms_database.db_path


def test_lot_compares_production_key_only_not_material_lot_or_current_stock(snapshots):
    result = lookup("lot_no", "LOT-01")
    assert result.unverified and result.details["candidate"]
    assert result.details["gaps"]
    mes, wms = result.sources
    assert (mes["field"], mes["rows"], mes["imported_at"]) == ("lot_id", 1, "2026-07-29")
    assert (wms["field"], wms["rows"]) == ("production_lot_id", 1)
    assert wms["dataset"] == "RAW_TRANSACTION_AUDIT"
    assert wms["data_as_of"] == "2026-07-22 10:00:00"
    assert "chưa kiểm chứng" in result.text.lower()
    assert "production_lot_id" in result.text and "LOT-MATERIAL" not in result.text
    material = lookup("lot_no", "LOT-MATERIAL")
    assert not material.details["candidate"]
    assert material.sources[1]["rows"] == 0


def test_item_counts_filtered_lots_and_valid_current_balances(snapshots):
    result = lookup("item_code", "ITEM-A")
    assert result.unverified and result.details["candidate"]
    mes, wms = result.sources
    assert (mes["field"], mes["rows"]) == ("product_id", 2)
    assert (wms["field"], wms["rows"]) == ("item_code", 2)
    assert wms["dataset"] == "CURRENT_BALANCE"
    assert wms["dataset_status"] == "PARTIAL"
    assert wms["data_as_of"] == "2026-07-27 13:00:00"
    assert "12.5" not in result.text
    assert not lookup("item_code", "ITEM-B").details["candidate"]
    for value in ("item-a", "ITEM-%", "ITEM-A' OR '1'='1"):
        unmatched = lookup("item_code", value)
        assert [s["rows"] for s in unmatched.sources] == [0, 0]
        assert not unmatched.details["candidate"]


def test_missing_disabled_or_incompatible_is_not_a_zero(snapshots, monkeypatch):
    with sqlite3.connect(snapshots) as db:
        db.execute("DELETE FROM schema_metadata WHERE key='schema_version'")
    result = lookup("item_code", "ITEM-A")
    assert result.sources[1]["status"] == "incompatible"
    assert "rows" not in result.sources[1] and not result.details["candidate"]
    monkeypatch.setenv("MES_WMS_DATABASE_ENABLED", "false")
    missing = snapshots.parent / "not-created.sqlite"
    monkeypatch.setenv("MES_DATABASE_PATH", str(missing))
    result = lookup("lot_no", "LOT-01")
    assert not missing.exists() and str(missing) not in result.text
    assert "disabled" in result.text and not result.details["candidate"]
    assert all("rows" not in s for s in result.sources)


def test_department_uses_exact_label_and_returns_only_a_count(tmp_path, monkeypatch):
    from src.api import config

    path = tmp_path / "directory.sqlite"
    monkeypatch.setattr(config, "EMPLOYEE_DIRECTORY_DB_PATH", path)
    with sqlite3.connect(path) as db:
        db.executescript("""
            CREATE TABLE employees(department TEXT COLLATE NOCASE, full_name TEXT);
            INSERT INTO employees VALUES ('D-A', 'redacted-example'),
                ('D-A', 'private-example'), ('d-a', 'excluded-example');
        """)
    result = lookup("department_code", "D-A")
    assert result.unverified and not result.details["candidate"]
    assert result.sources[0]["field"] == "department"
    assert result.sources[0]["rows"] == 2
    assert "example" not in repr(result)
    assert lookup("department_code", "D").sources[0]["rows"] == 0


def test_machine_and_line_need_explicit_process_mapping(snapshots, monkeypatch):
    from src.api import work_mms

    monkeypatch.setenv("MMS_VIEW_API_URL", "https://example.invalid")
    monkeypatch.setenv("MMS_VIEW_API_KEY", "synthetic")

    def get(client, slug, **params):
        assert slug == "machine-current-state" and params["machine_id"] == "M-1"
        return {"items": [{"machine_id": "M-1", "name": "private-example"},
                          {"machine_id": "M-10"}],
                "total": 2, "as_of_date": "2026-07-15"}

    monkeypatch.setattr(work_mms.MmsViewClient, "get", get)
    with sqlite3.connect(snapshots.parent / "mes.sqlite") as db:
        db.execute("""
            INSERT INTO process_steps(source_id, lot_id, route_id,
                                      process_id, process_order)
            VALUES (1, 'LOT-01', 'L-1', 'PROC-A', 1)
        """)
    for key, value in (("line_id", "L-1"), ("machine_id", "M-1")):
        unmapped = lookup(key, value)
        assert not unmapped.details["candidate"] and unmapped.details["gaps"]
        assert all(s["source_scope"] != "mes" for s in unmapped.sources)
        mappings = {key: {value: ["PROC-A"]}}
        result = lookup(key, value, mappings=mappings)
        assert result.details["candidate"] and result.unverified
        assert "PROC-A" in result.text and "private-example" not in repr(result)
        sources = {s["source_scope"]: s for s in result.sources}
        assert sources["mes"]["rows"] == 1
        if key == "machine_id":
            assert sources["mms"]["rows"] == 1
            assert sources["mms"]["data_as_of"] == "2026-07-15"
            monkeypatch.delenv("MMS_VIEW_API_KEY")
            missing = lookup(key, value, mappings=mappings)
            assert not missing.details["candidate"] and "disabled" in missing.text


def test_registry_is_private_and_arguments_cannot_supply_a_mapping():
    tool, = work_links.LINKS_TOOLS
    assert not tool.guest_allowed and tool.name in work_links.build_backends()
    schema = tool.schema()["function"]["parameters"]
    assert not schema["additionalProperties"]
    assert set(schema["required"]) == {"key", "value"}
    assert set(schema["properties"]["key"]["enum"]) == {
        "machine_id", "line_id", "department_code", "item_code", "lot_no", "material_id",
    }
    for result in (
        lookup("department_code", "D-A", guest=True),
        lookup("employee_id", "private-example"),
        lookup("machine_id", "M-1", process_id="PROC-A"),
        lookup("item_code", ""), lookup("item_code", "x" * 129),
        lookup("lot_no", " LOT-01"), lookup("line_id", ["x"]),
    ):
        assert not result.sources and result.unverified


def test_exact_product_resolver_reads_filtered_view(snapshots):
    assert work_links.product_for_lot('LOT-01') == 'ITEM-A'
    assert work_links.product_for_lot('TEST-01') is None
    assert work_links.product_for_lot('lot-01') is None
    assert work_links.product_for_lot("' OR 1=1 --") is None


def test_audit_uses_header_not_detail_product(snapshots):
    with sqlite3.connect(snapshots) as db:
        db.execute("UPDATE wms_raw_transaction_details SET product_id='UNRELATED'")
    assert work_links.audit_for_lot('LOT-01')['items'] == ['ITEM-A']
    assert work_links.audit_for_lot('LOT-MATERIAL')['items'] == []


def test_material_month_required_and_exact_match(snapshots, monkeypatch):
    from src.api import work_mms
    monkeypatch.setattr(work_mms, 'configured', lambda: True)
    def get(slug, **params):
        assert slug == 'material-usage' and params['month'] == '2026-11'
        return {'items':[{'material_id':'ITEM-A'}], 'total':1, 'as_of_date':'2026-12-08'}
    monkeypatch.setattr(work_mms, '_client', lambda: SimpleNamespace(get=get))
    assert lookup('material_id','ITEM-A').status == 'ERROR'
    result = lookup('material_id','ITEM-A',month='2026-11')
    assert result.details['candidate'] and result.unverified
    assert [s['field'] for s in result.sources] == ['material_id','item_code']
    assert not lookup('material_id','ITEM-B',month='2026-11').details['candidate']
    assert lookup('material_id','ITEM-A',month='2026-11',guest=True).status == 'DENIED'
    assert lookup('item_code','ITEM-A',month='2026-11').status == 'ERROR'


def test_auto_pick_prefers_linked_lot_and_survives_old_mes(snapshots):
    from src.api.work_sample import pick_lot
    mes = snapshots.parent / 'mes.sqlite'
    with sqlite3.connect(mes) as db:
        db.execute("INSERT INTO process_steps(source_id,lot_id,route_id,process_id,process_order) VALUES (1,'LOT-01','R','PROC-A',1)")
    result = pick_lot()
    assert result.details['lot'] == 'LOT-01' and 'PROC-A' in result.text
    assert '2026-07-29' in result.text
    with sqlite3.connect(mes) as db:
        db.execute('DROP VIEW v_lot_process_progress')
    snapshots.rename(snapshots.with_suffix('.offline'))
    result = pick_lot()
    assert result.status == 'PARTIAL' and result.details['lot'] in {'LOT-01','LOT-MATERIAL'}
    assert not snapshots.exists()


def test_pick_machine_prioritizes_maintenance_evidence_over_state_only(monkeypatch):
    from datetime import date
    from src.api import work_sample
    rows = {'machine-current-state':[{'machine_id':'AA','state_code':0}],
            'material-usage':[{'machine_id':'ZZ'}], 'downtime-reason-daily':[]}
    c = SimpleNamespace(get_anchor=lambda: SimpleNamespace(as_of_date=date(2026, 12, 11)),
                        get=lambda slug, **kwargs: {'items':rows[slug]}, s=SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(work_sample.work_mms, '_client', lambda: c)
    assert work_sample.pick_machine(7)[0] == 'ZZ'
