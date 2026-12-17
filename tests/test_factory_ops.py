import asyncio
import sqlite3
from types import SimpleNamespace

import pytest
from test_oracle_stage import inputs
from scripts import oracle_stage as stage, oracle_ops as ops
from src.api import work_factory as work


def extras():
    return {
        "machine": [("M-1",)],
        "qa_msm": [("M-1",)],
        "qa_msa": [],
        "bom": [("PROD-X", "001", "1", "2", "L1"), ("PROD-X", "001", "2", "100", "L1")],
        "versions": [("PROD-X", "1")],
        "wip": [("LOT-X", "PROD-X", "PR-01", "2026-12-15", "10", "1", "2", "3")],
        "plan": [("PROD-X", "A", "2026-12-01")],
        "transactions": [("T1", "LOT-X", "001", "2026-12-15")],
        "units": [("001", "pcs")],
    }


@pytest.fixture
def release(tmp_path, monkeypatch):
    pair = stage.build(inputs(), tmp_path, "dev", extension=(extras(), {}))
    folder = stage.prepare_mkhc(pair, "dev")
    for var, name in [("MES", "mes.sqlite"), ("MES_WMS", "mes_wms.sqlite")]:
        monkeypatch.setenv(var + "_DATABASE_ENABLED", "true")
        monkeypatch.setenv(var + "_DATABASE_PATH", str(folder / name))
    return folder


def test_report_exact_version_no_duplicate(release):
    data = work.report("LOT-X")
    assert data["machines"] == ["M-0", "M-1"]
    assert data["qa_msm"] == ["M-1"] and data["machine"] == ["M-1"]
    assert len(data["bom"]) == 1 and data["bom"][0]["qty"] == "2"
    assert len(data["materials"]) == 3 and len(data["transactions"]) == 1
    assert data["wip"][0]["process"] == "PR-01" and data["plan"][0]["version"] == "A"
    assert work.report("TEST-01") is None
    with sqlite3.connect(release / "mes_wms.sqlite") as db:
        db.execute("UPDATE schema_metadata SET value='x' WHERE key='batch_id'")
    with pytest.raises(ValueError):
        work.report("LOT-X")


def test_scenario_exact_units(release):
    assert work.scenario("001", "P1", "24", "pcs")["shortfall"] == "0.5"
    for invalid in ("1e9", "-1", "2,5", "NaN", "0"):
        with pytest.raises(ValueError):
            work.scenario("001", "P1", invalid, "pcs")
    with pytest.raises(ValueError):
        work.scenario("001", "P1", "2", "kg")


def test_no_extra_data_partial_and_guest(tmp_path, monkeypatch):
    folder = stage.prepare_mkhc(stage.build(inputs(), tmp_path, "dev"), "dev")
    for var, name in [("MES", "mes.sqlite"), ("MES_WMS", "mes_wms.sqlite")]:
        monkeypatch.setenv(var + "_DATABASE_ENABLED", "true")
        monkeypatch.setenv(var + "_DATABASE_PATH", str(folder / name))
    result = work.report("LOT-X")
    assert result["bom"] is None and result["wip"] is None and result["machines"]
    assert (
        asyncio.run(work.run({"lot": "LOT-X"}, SimpleNamespace(is_guest=True))).status
        == "DENIED"
    )
    assert (
        asyncio.run(work.run({"lot": "LOT-X"}, SimpleNamespace(is_guest=False))).status
        == "PARTIAL"
    )


def test_bound_queries_skip_unindexed_and_exclude_pii():
    class Cursor:
        def execute(self, sql, **kw):
            assert "*" not in sql and "STAFF" not in sql and "PLAN_DATA" not in sql
            assert "PW_TRANSACTION " not in sql

        def fetchmany(self, n):
            return []

    rows, errors = ops.extract(Cursor())
    assert "transactions" not in rows and "transactions" in errors
    assert "bom" in rows


def test_cron_credentials_fail_closed(tmp_path):
    p = tmp_path / "sample"
    p.write_text("{}")
    p.chmod(0o644)
    with pytest.raises(PermissionError):
        ops.credentials(p)


def test_exact_lot_machine_intersection_only(release, monkeypatch):
    from src.api import work_sample, work_mms

    class Client:
        s = SimpleNamespace(close=lambda: None)

        def fetch_all(self, slug):
            assert slug == "machines"
            return [
                {"machine_id": "M-10"},
                {"machine_id": "M-1"},
                {"machine_id": "m-0"},
            ]

    monkeypatch.setattr(work_mms, "_client", Client)
    assert work_sample.lot_machine("LOT-X") == "M-1"
    assert work_sample.lot_machine("LOT-XX") is None
    assert work_sample.lot_machine("TEST-01") is None


def test_unindexed_or_timeout_never_fakes_no_movements():
    class Cursor:
        def execute(self, sql):
            self.index = "ALL_IND_COLUMNS" in sql

        def fetchmany(self, n):
            if self.index:
                return [
                    ("PW_TRANSACTION", "TRANS_DATE"),
                    ("PW_TRANS_DETAIL", "TRANS_ID"),
                ]
            raise TimeoutError()

    data, errors = ops.extract(Cursor())
    assert not data and errors["transactions"] == "TimeoutError"


def test_no_extended_prod(tmp_path):
    with pytest.raises(ValueError):
        stage.build(inputs(), tmp_path, "prod", extension=(extras(), {}))


def test_forecast_is_a_bounded_scenario(release):
    result = work.scenario("001", "P1", "5", "pcs", 7)
    assert result["shortfall"] == "11.5" and result["full_days_covered"] == 4
    for days in [False, -1, 366, 0]:
        with pytest.raises(ValueError):
            work.scenario("001", "P1", "5", "pcs", days)


def test_sample_links_real_catalog(release, monkeypatch):
    from src.api import work_sample as s
    from src.api.work_agent import ToolResult
    from datetime import date

    monkeypatch.setattr(s, "machine_catalog", lambda: {"M-1"})
    monkeypatch.setattr(s, "pick_machine", lambda days: ("OTHER", date(2026, 12, 11)))

    async def dispatch(name, args):
        if name.startswith("mms_"):
            assert args["machine_id"] == "M-1"
        return ToolResult("sample", status="VERIFIED")

    result = asyncio.run(
        s.collect(
            "MES Lot mẫu WMS tồn và MMS trạng thái máy",
            {
                "mes_data",
                "wms_inventory",
                "factory_lot_report",
                "mms_get_machine_current_state",
            },
            dispatch,
            False,
        )
    )
    assert any("trùng MMS" in r.text for _, r in result)


def test_batch_digest_and_consumption(release):
    report = work.report("LOT-X")
    assert report["consumption"][0]["observed_qty"] == "1.5"
    assert report["consumption"][0]["approved_qty"] == "2"
    assert report["consumption"][0]["unit"] == "pcs"
    with sqlite3.connect(release / "mes.sqlite") as db:
        db.execute(
            "UPDATE lot_materials SET material_qty='1,5' WHERE material_id='001'"
        )
    assert work.report("LOT-X")["consumption"][0]["observed_qty"] is None
    result = ops.summary(release)
    assert result["visible_lots"] == 1 and result["with_material_in_stock"] == 1
    assert result["with_mms_code"] == 1 and result["with_qa_code"] == 1
    assert result["bom_products"] == 1 and result["wip_lots"] == 1
    assert "LOT-X" not in str(result)


def test_nightly_no_live_write(tmp_path, monkeypatch):
    import sys
    from pathlib import Path

    root = tmp_path / "meibook-sync"
    root.mkdir(mode=0o700)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(ops.socket, "gethostname", lambda: "mkacai-server")
    monkeypatch.setattr(sys, "argv", ["oracle_ops.py", "--nightly"])
    monkeypatch.setattr(ops, "credentials", lambda path: {})

    class Connection:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def cursor(self):
            return SimpleNamespace()

        def rollback(self):
            pass

    monkeypatch.setitem(
        sys.modules, "oracledb", SimpleNamespace(connect=lambda **kwargs: Connection())
    )
    monkeypatch.setattr(ops.stage, "extract", lambda c: inputs())
    monkeypatch.setattr(ops, "extract", lambda c: (extras(), {}))
    ops.main()
    import json

    report = json.loads((root / "latest-dev-report.json").read_text())
    assert report["metrics"]["visible_lots"] == 1
    assert stage.verify(root / "export-dev" / report["batch"], "dev")["stage_only"]
    assert not (root / "staging-prod").exists()


def test_rank_by_requested_data_not_date(release):
    from src.api import work_sample as s
    with sqlite3.connect(release/'mes.sqlite') as db:
        db.execute("INSERT INTO lots(source_id,lot_id,product_id,route_id,produce_date) VALUES(2,'LOT-A','PROD-A','R1','2099-01-01')")
        db.execute("INSERT INTO lot_materials(id,lot_id,route_id,material_id) VALUES(91,'LOT-A','R1','001')")
        db.execute("INSERT INTO lot_machines(id,lot_id,route_id,machine_id) VALUES(91,'LOT-A','R1','M-2')")
    assert s.pick_lot(question='BOM kế hoạch').details['lot']=='LOT-X'
    assert s.pick_lot({'M-1','M-2'}, 'MMS trạng thái máy', {'M-2'}, set()).details['lot']=='LOT-A'
    assert s.lot_machine('LOT-X', {'M-0','M-1'}, {'M-1'}, set())=='M-1'


def test_context_scope_and_no_maintenance_for_production_material(release,monkeypatch):
    from src.api import work_sample as s
    from src.api.work_agent import ToolResult
    from datetime import date
    monkeypatch.setattr(s,'machine_catalog',lambda:{'M-1'})
    monkeypatch.setattr(s,'machine_evidence',lambda days:({'M-1'},set()))
    monkeypatch.setattr(s,'pick_machine',lambda days:('M-1',date(2026,12,11)))
    async def dispatch(name,args):
        return ToolResult('ok',status='VERIFIED')
    result=asyncio.run(s.collect('MES WMS MMS chọn Lot có vật tư và máy, lịch sử dừng máy 7 ngày, tồn kho',{'factory_lot_report','mes_data','wms_inventory','mms_get_machine_current_state','mms_get_material_usage','mms_get_downtime'},dispatch,False))
    names=[n for n,r in result]
    assert 'factory_lot_report' in names and 'mms_get_material_usage' not in names
    data=work.report('LOT-X')
    assert data['counts']['machines']==2 and data['counts']['material_codes']==3
    assert data['bom_mes_wms']==['001']


def test_web_topics_and_references():
    from src.api import work_sample as s
    q=s.public_queries('PCB rủi ro dừng máy tồn kho Lot PRIVATE-901 web')
    assert 2<=len(q)<=3 and all('PCB' in text and 'PRIVATE' not in text for text in q)
    assert 'FMEA' in ' '.join(q)
    result=s.finish_sample('Mức rủi ro tổng quan: **Trung bình đến cao**', [('PCB','https://example.org/a')], False)
    assert 'Trung bình đến cao' not in result and 'https://example.org/a' in result
