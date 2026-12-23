"""Read-only Oracle pilot: build an isolated, target-bound SQLite pair. Never publish live."""
from __future__ import annotations

import argparse
from contextlib import closing
from datetime import datetime, timezone
import fcntl
import getpass
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import import_mes_database as mes, import_mes_wms as wms  # noqa: E402

# Positive projections: neither PERSON fields nor free-form notes enter the client.
COLUMNS = {t: cols.split() for t, cols in {
    'M_LOT': 'ID CREATE_DATE EDIT_DATE PRODUCT_ID LOT_ID PT_ID PT_VERSION_ID ROUTE_ID LOT_TYPE STATUS IS_RELEASE BOARD_LOT SHEET_LOT DATE_CODE PRODUCE_DATE PRODUCE_DATE_PROCESS_ID PRODUCE_DATE_PROCESS_ORDER PCS_LOT RELEASE_DATE TIME_UPDATE',
    'D_MAIN': 'ID EDIT_DATE CREATE_DATE LOT_ID ROUTE_ID PROCESS_ID PROCESS_ORDER T1 T2 T3 T4 P_OK P_NG_DEFECT P_NG_SCRAP S_OK S_NG_DEFECT S_NG_SCRAP B_OK B_NG_DEFECT B_NG_SCRAP T1_DATE T2_DATE T3_DATE T4_DATE OUTPUT_MAX_B OUTPUT_MAX_S OUTPUT_MAX_P IS_MOVE_STEP PROCESS_PHYSICAL_SUB MOVING_STATUS',
    'P_ERROR': 'ID CREATE_DATE EDIT_DATE ERROR_ID ERROR_NAME ERROR_TYPE STATUS DELETED PROCESS_ID ERROR_NAME_VI ERROR_NAME_JA ERROR_NAME_EN ERROR_NAME_CH PRIORITY_ERROR',
    'D_ERROR': 'ID CREATE_DATE EDIT_DATE LOT_ID ROUTE_ID PROCESS_ID PROCESS_ORDER ERROR_TYPE ERROR_ID QTY ERROR_TIME ERROR_TIME_UNIX',
    'D_MACHINE': 'ID LOT_ID ROUTE_ID PROCESS_ID PROCESS_ORDER MACHINE_ID LINE_ID CONFIRM_TIME_DATE',
    'D_MATERIAL': 'ID LOT_ID ROUTE_ID PROCESS_ID PROCESS_ORDER MATERIAL_ID MATERIAL_LOT_ID MATERIAL_QTY PROCESS_WAREHOUSE_ID CREATE_DATE',
    'PW_PROCESS': 'ID CREATE_DATE EDIT_DATE PROCESS_ID PROCESS_NAME PROCESS_PHYSICAL_ID STATUS IS_CHECK_MATERIAL',
    'PW_CURRENT_ITEM': 'ID CREATE_DATE EDIT_DATE PROCESS_ID ITEM_CODE QTY TIME_UPDATE TIME_UPDATE_UNIX TRANS_ID',
}.items()}
FILES = ('mes.sqlite', 'mes_wms.sqlite')
LIMIT = 50000


def extract(cursor):
    cursor.execute('SET TRANSACTION READ ONLY')
    deadline = time.monotonic() + 180
    tables = {}
    for table, columns in COLUMNS.items():
        owner = 'MES_WMS' if table.startswith('PW_') else 'MES_DATA'
        cursor.execute(f"SELECT {','.join(columns)} FROM {owner}.{table}")
        rows = tables[table] = []
        while True:
            if time.monotonic() >= deadline:
                raise TimeoutError('batch deadline')
            page = cursor.fetchmany(500)
            if not page:
                break
            if len(rows) + len(page) > LIMIT:
                raise ValueError('row cap exceeded')
            for values in page:
                rows.append(dict(zip(columns, [v.isoformat(sep=' ') if isinstance(v, datetime) else v
                                               for v in values], strict=True)))
    return tables


def digest(path):
    return {'bytes': path.stat().st_size, 'sha256': mes._sha256(path)}


def fingerprint(rows):
    h = hashlib.sha256()
    size = 0
    for row in rows:
        data = json.dumps(row, sort_keys=True, default=str, ensure_ascii=False).encode() + b'\n'
        h.update(data)
        size += len(data)
    return {'rows': len(rows), 'bytes': size, 'sha256': h.hexdigest()}


def coverage(db):
    # Only aggregate distinct codes; never join per-step facts directly.
    result = {}
    for name, left, right in (
        ('material', 'SELECT material_id FROM lot_materials', 'SELECT item_code FROM stock.v_wms_current_balance_by_process_item'),
        ('warehouse', 'SELECT process_warehouse_id FROM lot_materials', 'SELECT process_id FROM stock.wms_processes'),
        ('physical', 'SELECT process_physical_sub FROM process_steps', 'SELECT process_physical_id FROM stock.wms_processes'),
    ):
        result[name] = db.execute(
            f'WITH common(code) AS ({left} INTERSECT {right}) SELECT COUNT(code) FROM common'
        ).fetchone()[0]
    result['linked_lots'] = db.execute("""SELECT COUNT(DISTINCT l.lot_id)
        FROM v_lot_error_summary v JOIN lots l ON l.lot_pk=v.lot_pk
        JOIN lot_materials m ON m.lot_id=l.lot_id AND m.route_id=l.route_id
        JOIN stock.v_wms_current_balance_by_process_item b ON b.item_code=m.material_id""").fetchone()[0]
    return result


def populate_mes(db, rows, proofs, stamp):
    db.execute('PRAGMA foreign_keys=ON')
    db.executescript(mes.DEFAULT_SCHEMA_PATH.read_text())
    batches = {t: [{col: r.get(col) for col in cols} for r in rows[t]] for t, cols in mes.RAW_TABLE_COLUMNS.items()}
    lots = mes._insert_lots(db, batches['M_LOT'])
    catalog = mes._insert_catalog(db, batches['P_ERROR'])
    mes._insert_error_events(db, batches['D_ERROR'], lots, catalog)
    mes._insert_process_steps(db, batches['D_MAIN'], lots)
    for table, dest in [('D_MACHINE','lot_machines'), ('D_MATERIAL','lot_materials')]:
        cols = COLUMNS[table]
        definitions = ','.join('id INTEGER PRIMARY KEY' if k == 'ID' else k + ' TEXT' for k in cols)
        db.execute(f'CREATE TABLE {dest} ({definitions})')
        db.executemany(f"INSERT INTO {dest} VALUES ({','.join('?' for _ in cols)})",
                       ([r.get(k) for k in cols] for r in rows[table]))
        db.execute(f'CREATE INDEX idx_{dest}_step ON {dest}(lot_id,route_id,process_id,process_order)')
    mes._write_metadata(db, proofs, {t: len(rows[t]) for t in proofs}, stamp)
    for table in proofs:
        info = json.loads(proofs[table].read_text())
        db.execute('UPDATE import_batches SET source_path=?,source_sha256=?,source_size_bytes=? WHERE source_name=?',
                   ('oracle-projection:'+table, info['sha256'], info['bytes'], table))


def build(rows, base, target, *, extension=None):
    if extension is not None and target != 'dev':
        raise ValueError('extended pilot is Dev only')
    if target not in ('dev', 'prod') or set(rows) != set(COLUMNS):
        raise ValueError('target or table list')
    for t, data in rows.items():
        if not data or len(data) > LIMIT or any(set(r) - set(COLUMNS[t]) for r in data):
            raise ValueError('empty, oversized or unexpected projection')
    for r in rows['PW_CURRENT_ITEM']:
        if not re.fullmatch(r'[0-9]+(?:\.[0-9]+)?', str(r.get('QTY')).strip()):
            raise ValueError('invalid or ambiguous WMS quantity')
    if any(not r.get('TIME_UPDATE') for r in rows['PW_CURRENT_ITEM']):
        raise ValueError('missing current stock timestamp')
    for table in ('D_MACHINE', 'D_MATERIAL', 'D_MAIN'):
        for row in rows[table]:
            if row.get('ID') is None or not re.fullmatch('[0-9]+', str(row.get('PROCESS_ORDER'))):
                raise ValueError('invalid step key')
            if any(not str(row.get(k) or '').strip() for k in ('LOT_ID', 'ROUTE_ID', 'PROCESS_ID')):
                raise ValueError('missing step key')
    plan = wms.plan_from_rows(wms.ParsedRow(t, {k:r.get(k) for k in wms.RAW_TABLE_COLUMNS[t]})
                              for t in ('PW_CURRENT_ITEM','PW_PROCESS') for r in rows[t])
    stamp = datetime.now(timezone.utc).isoformat()
    batch = uuid.uuid4().hex
    base.mkdir(mode=0o700, parents=True, exist_ok=True)
    report = {'batch_id':batch, 'target':target, 'stage_only':True, 'created_utc':stamp,
              'sources':{t:fingerprint(data) for t,data in rows.items()}, 'plant':'UNCONFIRMED',
              'mes_schema':mes.SCHEMA_VERSION, 'wms_contract':wms.DATA_CONTRACT_VERSION}
    report['max_observed'] = {
        t: {col: max((str(r[col]) for r in data if r.get(col)), default=None)
            for col in COLUMNS[t] if col in ('TIME_UPDATE', 'T4_DATE', 'ERROR_TIME', 'CONFIRM_TIME_DATE', 'CREATE_DATE')}
        for t, data in rows.items()}
    with tempfile.TemporaryDirectory(dir=base, prefix='.building-') as tmp:
        work = Path(tmp)
        pair = work / batch
        pair.mkdir(mode=0o700)
        proofs = {}
        for table, proof in report['sources'].items():
            proofs[table] = work / table
            proofs[table].write_text(json.dumps(proof))
        with closing(sqlite3.connect(pair / FILES[0])) as db, db:
            populate_mes(db, rows, {t:p for t,p in proofs.items() if not t.startswith('PW_')}, stamp)
            if extension is not None:
                from scripts.oracle_ops import store
                report['ops'] = store(db, extension)
        proof = work / 'MES_WMS'
        proof.write_text(json.dumps({t:v for t,v in report['sources'].items() if t.startswith('PW_')}))
        with closing(sqlite3.connect(pair / FILES[1])) as db, db:
            wms._populate_database(db, proof, wms.DEFAULT_SCHEMA_PATH, plan, stamp, oracle_stage=True)
            db.execute("UPDATE import_batches SET source_path='oracle-projection:MES_WMS'")
        for f in FILES:
            (pair / f).chmod(0o600)
            with closing(sqlite3.connect(pair / f)) as db, db:
                db.executemany('INSERT INTO schema_metadata VALUES (?,?)', [('batch_id',batch),('target',target)])
        with closing(sqlite3.connect(pair / FILES[0])) as db:
            db.execute('ATTACH DATABASE ? AS stock', (str(pair / FILES[1]),))
            report['overlap'] = coverage(db)
        report['files'] = {f:digest(pair / f) for f in FILES}
        (pair / 'manifest.json').write_text(json.dumps(report, indent=2))
        verify(pair, target)
        pair.rename(base / batch)
    return base / batch


def verify(pair, target):
    if pair.is_symlink() or not re.fullmatch('[a-f0-9]{32}', pair.name):
        raise ValueError('invalid batch')
    if {f.name for f in pair.iterdir()} != {*FILES, 'manifest.json'} or any(f.is_symlink() for f in pair.iterdir()):
        raise ValueError('unexpected batch contents')
    manifest = json.loads((pair / 'manifest.json').read_text())
    if (target not in ('dev','prod') or manifest['target'] != target or manifest['batch_id'] != pair.name
            or manifest['stage_only'] is not True or manifest['plant'] != 'UNCONFIRMED'):
        raise ValueError('batch mismatch')
    for file in FILES:
        path = pair / file
        if digest(path) != manifest['files'][file]:
            raise ValueError('checksum mismatch')
        with closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro', uri=True)) as db:
            db.execute('PRAGMA trusted_schema=OFF')
            db.execute('PRAGMA query_only=ON')
            meta = dict(db.execute('SELECT key,value FROM schema_metadata'))
            if meta['batch_id'] != pair.name or meta['target'] != target:
                raise ValueError('database target mismatch')
            if db.execute('PRAGMA integrity_check').fetchone() != ('ok',) or db.execute('PRAGMA foreign_key_check').fetchone():
                raise ValueError('database integrity')
            if file == FILES[1]:
                if not wms.validate_snapshot_connection(db, oracle_stage=True)['compatible']:
                    raise ValueError('WMS contract')
                tables = {'PW_PROCESS':'wms_processes','PW_CURRENT_ITEM':'wms_current_balances'}
            else:
                tables = {'M_LOT':'lots','D_MAIN':'process_steps','P_ERROR':'error_catalog','D_ERROR':'error_events',
                          'D_MACHINE':'lot_machines','D_MATERIAL':'lot_materials'}
                if meta['schema_version'] != mes.SCHEMA_VERSION or not db.execute('SELECT 1 FROM v_lot_process_progress LIMIT 1').fetchone():
                    raise ValueError('MES contract')
            for source, table in tables.items():
                count = db.execute(f'SELECT COUNT(*) FROM {table}').fetchone()[0]
                if not count or count != manifest['sources'][source]['rows']:
                    raise ValueError('source count mismatch')
    return manifest


def prepare_mkhc(pair, target):
    """Copy a verified batch after explicit site approval. Never edit staging or live."""
    manifest = verify(pair, target)
    dest = pair.parent / ('release-' + pair.name)
    if dest.exists():
        raise FileExistsError('release exists')
    with tempfile.TemporaryDirectory(dir=pair.parent) as tmp:
        work = Path(tmp) / 'release'
        work.mkdir(mode=0o700)
        for file in FILES:
            shutil.copyfile(pair / file, work / file)
            if digest(work / file) != manifest['files'][file]:
                raise ValueError('changed during copy')
            (work / file).chmod(0o600)
        with closing(sqlite3.connect(work / FILES[1])) as db, db:
            db.execute("UPDATE schema_metadata SET value='MKHC' WHERE key='plant_id' AND value='UNCONFIRMED'")
        if not wms.validate_snapshot(work / FILES[1])['compatible']:
            raise ValueError('runtime contract')
        manifest.update(plant='MKHC', stage_only=False, files={f:digest(work / f) for f in FILES})
        (work / 'manifest.json').write_text(json.dumps(manifest, indent=2))
        work.rename(dest)
    return dest


def pull_latest_dev(base, now=None):
    """Only accept today's completed AI-server export, never yesterday's success."""
    from zoneinfo import ZoneInfo

    zone = ZoneInfo('Asia/Ho_Chi_Minh')
    report = json.loads(subprocess.check_output([
        'ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10', 'mkacai-prod',
        'cat ~/meibook-sync/latest-dev-report.json',
    ], timeout=30))
    now = now or datetime.now(timezone.utc)
    finished = datetime.fromisoformat(report['finished'])
    if (finished.tzinfo is None or finished > now
            or finished.astimezone(zone).date() != now.astimezone(zone).date()):
        raise ValueError('no current Dev export')
    return pull_dev(report['batch'], base, finished=finished)


def pull_dev(batch, base, *, finished=None):
    if not re.fullmatch('[0-9a-f]{32}', batch):
        raise ValueError('invalid batch')
    base.mkdir(mode=0o700, parents=True, exist_ok=True)
    def validate(pair):
        manifest = verify(pair, 'dev')
        if finished is not None:
            created = datetime.fromisoformat(manifest['created_utc'])
            # The server limits a nightly run to 600 seconds.
            if created.tzinfo is None or not 0 <= (finished - created).total_seconds() <= 600:
                raise ValueError('export timestamp mismatch')

    if (base / batch).exists():
        if finished is None or (base / batch).is_symlink():
            raise FileExistsError('batch exists')
        validate(base / batch)
        return base / batch
    with tempfile.TemporaryDirectory(dir=base, prefix='.pull-') as tmp:
        pair = Path(tmp) / batch
        pair.mkdir(mode=0o700)
        for name in ('manifest.json', *FILES):
            subprocess.run(['scp','-q','-o','BatchMode=yes',
                            f'mkacai-prod:meibook-sync/export-dev/{batch}/{name}',str(pair / name)], check=True)
        validate(pair)
        pair.rename(base / batch)
    return base / batch


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument('--dry-run', action='store_true', help='build and validate a temporary pair only')
    modes.add_argument('--pilot', action='store_true', help='dry-run then ask to retain the validated staging batch')
    modes.add_argument('--verify', type=Path)
    modes.add_argument('--prepare-mkhc', type=Path)
    modes.add_argument('--pull-dev', metavar='BATCH')
    modes.add_argument('--pull-latest-dev', action='store_true', help='stage only today’s verified Dev export (Vietnam time)')
    parser.add_argument('--target', choices=('dev','prod'), required=True)
    args = parser.parse_args()
    if args.prepare_mkhc:
        print(prepare_mkhc(args.prepare_mkhc, args.target))
        return
    if args.verify:
        verify(args.verify, args.target)
        print('Validated staged pair only.')
        return
    if args.pull_dev is not None or args.pull_latest_dev:
        if args.target != 'dev' or ROOT != Path('/home/jkl/Code/meiwork/services/meibook'):
            parser.error('Dev checkout only')
        branch = subprocess.check_output(['git', 'branch', '--show-current'], cwd=ROOT, text=True).strip()
        if branch != 'dev':
            parser.error('not the Dev branch')
        base = ROOT / 'data/staging/oracle'
        if args.pull_latest_dev:
            try:
                print(pull_latest_dev(base))
            except ValueError:
                parser.error('No valid current Dev batch. Check server clock, nightly status and manifest.')
        else:
            print(pull_dev(args.pull_dev, base))
        return
    import socket
    if socket.gethostname() != 'mkacai-server' or not sys.stdin.isatty():
        parser.error('Interactive AI server terminal required')
    import oracledb
    root = Path.home() / 'meibook-sync'
    root.mkdir(mode=0o700, exist_ok=True)
    if root.is_symlink() or root.stat().st_mode & 0o077:
        parser.error('private staging directory required')
    with (root / '.lock').open('a') as lock, tempfile.TemporaryDirectory(dir=root) as tmp:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        user = input('Oracle username: ').strip()
        with oracledb.connect(user=user, password=getpass.getpass('Oracle password: '),
                              dsn=os.environ['MES_ORACLE_DSN'], tcp_connect_timeout=6, retry_count=0) as conn:
            conn.call_timeout = 15000
            rows = extract(conn.cursor())
            conn.rollback()
        base = root / ('export-dev' if args.target == 'dev' else 'staging-prod')
        pair = build(rows, Path(tmp), args.target)
        report = verify(pair, args.target)
        print('Validated dry run. Target:', args.target, 'Site unconfirmed. No live changes.')
        print('Exact intersections (not confirmed mappings):', report['overlap'])
        if args.pilot and input('Keep this approved staging batch only? [y/N] ').strip().lower() == 'y':
            base.mkdir(mode=0o700, exist_ok=True)
            if base.is_symlink() or (base / pair.name).exists():
                raise ValueError('unsafe staging destination')
            pair.rename(base / pair.name)
            print('Staged only:', pair.name)


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        print('Stage failed:', type(exc).__name__, getattr(exc.args[0], 'full_code', '') if exc.args else '', file=sys.stderr)
        sys.exit(1)
