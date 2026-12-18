"""Staging only: no network, production records or Oracle driver required."""
import json
import sqlite3
from contextlib import closing

import pytest

from scripts import oracle_stage as job
from scripts import import_mes_wms as wms


def inputs():
    step = dict(ID=1, LOT_ID='LOT-X', PROCESS_ID='PR-01', ROUTE_ID='R1', PROCESS_ORDER='01')
    return {
        'M_LOT': [dict(ID=1, LOT_ID='LOT-X', PRODUCT_ID='PROD-X', ROUTE_ID='R1')],
        'D_MAIN': [dict(step, T4_DATE='2026-12-15 01:00:00')],
        'P_ERROR': [dict(ID=1, PROCESS_ID='PR-01', ERROR_ID='E', ERROR_TYPE='A')],
        'D_ERROR': [dict(step, ERROR_ID='E', ERROR_TYPE='A', QTY='3')],
        'D_MACHINE': [dict(step, ID=i, MACHINE_ID=f'M-{i}') for i in range(2)],
        'D_MATERIAL': [dict(step, ID=i, MATERIAL_ID=f'00{i}', MATERIAL_QTY='1.5') for i in range(3)],
        'PW_PROCESS': [dict(ID=1, PROCESS_ID='P1', PROCESS_NAME='Demo')],
        'PW_CURRENT_ITEM': [dict(ID=1, PROCESS_ID='P1', ITEM_CODE='001', QTY='23.5', TIME_UPDATE='2026-12-15 02:00:00')],
    }


def test_build_pair_without_promoting(tmp_path):
    batch = job.build(inputs(), tmp_path, 'dev')
    assert job.verify(batch, 'dev')['target'] == 'dev'
    with pytest.raises(ValueError):
        job.verify(batch, 'prod')
    assert not (tmp_path / 'mes.sqlite').exists()
    with closing(sqlite3.connect(batch / 'mes.sqlite')) as db:
        assert db.execute('select total_error_qty from v_lot_error_summary').fetchone() == (3,)
        assert db.execute('select count(*) from lot_machines').fetchone() == (2,)
        assert db.execute('select count(*) from lot_materials').fetchone() == (3,)
        assert db.execute('select latest_process_id from v_lot_process_progress').fetchone() == ('PR-01',)
    with closing(sqlite3.connect(batch / 'mes_wms.sqlite')) as db:
        assert db.execute('select item_code,quantity_decimal from v_wms_current_balance_by_process_item').fetchone() == ('001','23.5')
        assert dict(db.execute('select key,value from schema_metadata'))['source_schema'] == 'MES_WMS'
    assert not wms.validate_snapshot(batch / 'mes_wms.sqlite')['compatible']
    with (batch / 'mes.sqlite').open('ab') as f:
        f.write(b'changed')
    with pytest.raises(ValueError):
        job.verify(batch, 'dev')


@pytest.mark.parametrize('table', ['M_LOT', 'D_MAIN', 'PW_CURRENT_ITEM', 'D_MACHINE', 'D_MATERIAL'])
def test_duplicates_not_published(tmp_path, table):
    rows = inputs()
    rows[table] *= 2
    with pytest.raises((ValueError, sqlite3.IntegrityError)):
        job.build(rows, tmp_path, 'prod')
    assert not list(tmp_path.rglob('manifest.json'))


def test_ambiguous_quantity_or_missing_source_aborts(tmp_path):
    for bad in ['1,23', None, '-5']:
        rows = inputs()
        rows['PW_CURRENT_ITEM'][0]['QTY'] = bad
        with pytest.raises(ValueError):
            job.build(rows, tmp_path, 'dev')
    assert not list(tmp_path.rglob('manifest.json'))


def test_source_is_read_only_and_projection_is_closed():
    calls = []
    class Cursor:
        def execute(self, sql):
            calls.append(sql)
            self.table = sql.split()[-1].split('.')[-1]
            self.done = False
        def fetchmany(self, size):
            assert size <= 1000
            if self.done:
                return []
            self.done = True
            return [tuple(row.get(c) for c in job.COLUMNS[self.table]) for row in inputs()[self.table]]
    rows = job.extract(Cursor())
    assert set(rows) == set(inputs())
    assert calls[0] == 'SET TRANSACTION READ ONLY'
    for sql in calls[1:]:
        assert sql.startswith('SELECT ') and '*' not in sql
        assert not any(x in sql for x in ('USER_ID', 'STAFF_', 'NOTE', 'SALE_ORDER', 'PW_TRANSACTION', 'PW_TRANS_DETAIL'))
    assert 'STAFF_NAME' not in json.dumps(rows)


def test_pull_validates_before_publish_and_rejects_wrong_target(tmp_path, monkeypatch):
    import shutil
    source = tmp_path / 'source'
    dest = tmp_path / 'receiver'
    dev = job.build(inputs(), source, 'dev')
    prod = job.build(inputs(), source, 'prod')
    def transfer(cmd, check):
        assert 'export-dev/' in cmd[-2] and check
        batch, name = cmd[-2].split('/')[-2:]
        shutil.copyfile(source / batch / name, cmd[-1])
    monkeypatch.setattr(job.subprocess, 'run', transfer)
    assert job.pull_dev(dev.name, dest) == dest / dev.name
    with pytest.raises(ValueError):
        job.pull_dev(prod.name, dest)
    assert not (dest / prod.name).exists()
    with pytest.raises(ValueError):
        job.pull_dev('../escape', dest)
    with pytest.raises(FileExistsError):
        job.pull_dev(dev.name, dest)
    assert job.verify(dev, 'dev')['overlap']['linked_lots'] == 1


def test_latest_dev_rejects_stale_report_before_transfer(tmp_path, monkeypatch):
    from datetime import datetime, timezone
    now = datetime(2026, 12, 17, 18, tzinfo=timezone.utc)  # 01:00 next day in VN
    report = {'finished': '2026-12-17T16:59:59+00:00', 'batch': 'a' * 32}
    monkeypatch.setattr(job.subprocess, 'check_output', lambda *a, **kw: json.dumps(report))
    monkeypatch.setattr(job.subprocess, 'run', lambda *a, **kw: pytest.fail('unexpected scp'))
    for stamp in (report['finished'], '2026-12-17T19:00:00+00:00', '2026-12-18T00:00:00'):
        report['finished'] = stamp
        with pytest.raises(ValueError):
            job.pull_latest_dev(tmp_path / 'dest', now)
    assert not (tmp_path / 'dest').exists()


def test_latest_dev_checks_manifest_and_is_repeatable(tmp_path, monkeypatch):
    from datetime import datetime, timezone, timedelta
    import shutil
    source = job.build(inputs(), tmp_path / 'exports', 'dev')
    dest = tmp_path / 'dest'
    now = datetime.now(timezone.utc)
    report = {'finished': now.isoformat(), 'batch': source.name}
    monkeypatch.setattr(job.subprocess, 'check_output', lambda *a, **kw: json.dumps(report))

    def transfer(cmd, check):
        assert check and '/export-dev/' in cmd[-2]
        shutil.copyfile(source / cmd[-2].split('/')[-1], cmd[-1])

    monkeypatch.setattr(job.subprocess, 'run', transfer)
    manifest = source / 'manifest.json'
    original = manifest.read_text()
    manifest.write_text(json.dumps({**json.loads(original), 'created_utc': (now-timedelta(days=2)).isoformat()}))
    with pytest.raises(ValueError):
        job.pull_latest_dev(dest, now)
    assert not (dest / source.name).exists()
    manifest.write_text(original)
    assert job.pull_latest_dev(dest, now) == dest / source.name
    monkeypatch.setattr(job.subprocess, 'run', lambda *a, **kw: pytest.fail('duplicate transfer'))
    assert job.pull_latest_dev(dest, now) == dest / source.name


def test_unapproved_fields_fail_before_build(tmp_path):
    rows = inputs()
    rows['D_MAIN'][0]['STAFF_NAME'] = 'synthetic'
    with pytest.raises(ValueError):
        job.build(rows, tmp_path, 'dev')
    assert not list(tmp_path.iterdir())


def test_confirmed_pair_preserves_origin_and_supports_work(tmp_path, monkeypatch):
    import asyncio
    from src.api import work_sample, work_plan
    data = inputs()
    data['D_MATERIAL'][1]['MATERIAL_ID'] = 'MAT-001'
    data['PW_CURRENT_ITEM'][0]['ITEM_CODE'] = 'MAT-001'
    batch = job.build(data, tmp_path, 'dev')
    release = job.prepare_mkhc(batch, 'dev')
    assert job.verify(batch, 'dev')['stage_only']
    assert wms.validate_snapshot(release / 'mes_wms.sqlite')['compatible']
    for var, file in [('MES', 'mes.sqlite'), ('MES_WMS', 'mes_wms.sqlite')]:
        monkeypatch.setenv(var + '_DATABASE_ENABLED', 'true')
        monkeypatch.setenv(var + '_DATABASE_PATH', str(release / file))
    assert work_sample.linked_lots() == {'LOT-X'}
    result = asyncio.run(work_plan.resolve_materials('LOT-X'))
    assert result.details['items'] == ['MAT-001']
    assert 'D_MATERIAL' in result.sources[0]['title']
    with sqlite3.connect(release / 'mes.sqlite') as db:
        db.execute("UPDATE schema_metadata SET value='different' WHERE key='batch_id'")
    assert not work_sample.linked_lots()
    assert not asyncio.run(work_plan.resolve_materials('LOT-X')).details.get('items')
