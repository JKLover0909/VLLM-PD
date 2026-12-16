"""Bounded, read-only evidence selection for an explicitly requested example."""
from __future__ import annotations

import asyncio
import json
import re
import sqlite3
from contextlib import closing
from datetime import timedelta

from src.api import work_links as links, work_mms
from src.api.work_agent import ToolResult
from src.api.work_plan import resolve_materials
from src.integrations.mes_database import MesDatabase
from src.integrations.mes_wms_database import MesWmsDatabase
from src.integrations import mes_wms_contract as wms

PUBLIC_QUERY = 'manufacturing OEE downtime availability loss versus lost production ideal cycle time'


def requested(question, allowed):
    if not {'mes_data', 'wms_inventory'} <= allowed:
        return False
    text = question.casefold()
    return bool('mes' in text and 'wms' in text and
                re.search(r'tồn|nhật ký|liên kết|đối chiếu|在庫|照合', text) and
                re.search(r'(?:\blot\b|\blô\b)\s+(?:bất k[ỳì]|ngẫu nhiên|mẫu)|(?:tự )?chọn (?:một |1 )?(?:lot|lô)\b|任意のロット', text)
                and not re.search(r'(?:\blot\b|\blô\b|ロット)\s*[:#]?\s*[a-z0-9_.-]*[0-9_-]|không (?:tự )?chọn', text))


def linked_lots():
    warehouse = MesWmsDatabase.from_env()
    if not warehouse or not warehouse.available:
        return set()
    with closing(links._read(warehouse.db_path)) as db:
        if not wms.validate_snapshot_connection(db)['compatible']:
            return set()
        ready = db.execute("""SELECT COUNT(*) FROM wms_dataset_evidence
            WHERE dataset IN (?, ?) AND status != 'SUPPRESSED'
            AND source_state='PRESENT_NONEMPTY'""", (wms.DATASET_AUDIT, wms.DATASET_CURRENT)).fetchone()[0]
        if ready != 2:
            return set(links.matched_materials(db))
        return {row[0] for row in db.execute("""SELECT DISTINCT d.production_lot_id
            FROM wms_raw_transaction_details d JOIN wms_raw_transaction_headers h USING(trans_id)
            JOIN v_wms_current_balance_by_process_item b ON b.item_code=h.item_code
            WHERE d.production_lot_id IS NOT NULL AND d.production_lot_id<>''
            ORDER BY d.production_lot_id LIMIT 500""")}


def pick_lot():
    mes = MesDatabase.from_env()
    if not mes or not mes.available:
        return ToolResult('MES chưa có snapshot.', status='UNAVAILABLE')
    try:
        candidates = linked_lots()
    except (OSError, sqlite3.Error, ValueError):
        candidates = set()
    with closing(links._read(mes.db_path)) as db:
        progress = bool(db.execute("SELECT 1 FROM sqlite_master WHERE name='v_lot_process_progress'").fetchone())
        process_col = 'p.latest_process_id' if progress else 'NULL'
        fields = f'{process_col},p.latest_recorded_at' if progress else 'NULL,NULL'
        join = 'LEFT JOIN v_lot_process_progress p ON p.lot_id=l.lot_id' if progress else ''
        marks = ','.join('?' for _ in candidates) or 'NULL'
        row = db.execute(f'''SELECT l.lot_id,l.product_id,{fields}
            FROM v_lot_error_summary l {join}
            ORDER BY CASE WHEN l.lot_id COLLATE BINARY IN ({marks}) THEN 0 ELSE 1 END,
                     {process_col} IS NULL, l.produce_date DESC,l.lot_id LIMIT 1''',
                         tuple(candidates)).fetchone()
        stamp = db.execute("SELECT value FROM schema_metadata WHERE key='imported_at'").fetchone()
    if not row:
        return ToolResult('MES không có Lot phù hợp.', status='NOT_FOUND')
    lot, product, process, recorded = row
    imported = stamp[0] if stamp else None
    data = dict(lot=lot, product_id=product, latest_process=process, recorded_at=recorded, imported_at=imported)
    text = 'Lot mẫu MES, ưu tiên có tham chiếu kho. ' + json.dumps(data, ensure_ascii=False)
    if not process:
        text += ' Snapshot thiếu thông tin công đoạn; không suy diễn.'
    return ToolResult(text, [{'title': 'MES · Lot mẫu', 'type': 'database', 'imported_at': imported}],
                      details={'lot': lot}, status='VERIFIED' if process else 'PARTIAL')


def pick_machine(days):
    """Use observed identifiers only. Selection never implies this machine ran the lot."""
    client = work_mms._client()
    try:
        end = client.get_anchor().as_of_date
        dates = dict(from_date=str(end - timedelta(days=days - 1)), to_date=str(end))
        def rows(slug, **params):
            try:
                return client.get(slug, page_size=250, **params)['items']
            except Exception:
                return []
        states = rows('machine-current-state')
        known = {r['machine_id'] for r in states if r.get('machine_id') and r.get('state_code') is not None}
        down = {r['machine_id'] for r in rows('downtime-reason-daily', **dates) if r.get('machine_id')}
        used = {r['machine_id'] for r in rows('material-usage', month=end.strftime('%Y-%m')) if r.get('machine_id')}
        ids = known | down | used
        if not ids:
            ids = {r['machine_id'] for r in rows('machines', active_only='true') if r.get('machine_id')}
        if not ids:
            return None, end
        def rank(code):
            coverage = int(code in known) + int(code in down) + int(code in used)
            return -coverage, code not in down, code not in used, code
        return min(ids, key=rank), end
    finally:
        client.s.close()


async def collect(question, allowed, dispatch, web_requested):
    """Independent reads fail separately. Never send sample IDs to the search provider."""
    async def safe_read(fn, *args):
        try:
            return await asyncio.wait_for(asyncio.to_thread(fn, *args), 15)
        except Exception:
            return None

    async def business():
        mes = await safe_read(pick_lot)
        if not mes:
            return [('mes_data', ToolResult('Không đọc được snapshot MES.', status='UNAVAILABLE'))]
        steps = [('mes_data', mes)]
        if not mes.details.get('lot'):
            return steps
        audit = await resolve_materials(mes.details['lot'])
        if audit.status == 'UNAVAILABLE':
            return steps + [('wms_inventory', audit)]
        if audit.sources:
            audit.text += f" Mốc nguồn WMS: {audit.sources[0].get('data_as_of') or 'chưa rõ'}."
        steps.append(('lookup_work_links', audit))
        codes = audit.details.get('items', [])[:4]
        inventory = await asyncio.gather(*(dispatch('wms_inventory', {
            'question': f'WMS tồn kho theo công đoạn của mã vật tư {code}'}) for code in codes))
        for code, result in zip(codes, inventory):
            result.text = f'{code}: {result.text}'
            steps.append(('wms_inventory', result))
        return steps

    async def maintenance():
        name = 'mms_get_machine_current_state'
        if 'mms' not in question.casefold():
            return []
        if name not in allowed:
            return [(name, ToolResult('MMS chưa cấu hình.', status='UNAVAILABLE'))]
        match = re.search(r'(?:máy|設備|機台)\s*[:#]?\s*([A-Za-z0-9_.-]*[0-9][A-Za-z0-9_.-]*)', question, re.I)
        if not match and not re.search(r'máy\s+(?:bất k[ỳì]|mẫu|ngẫu nhiên)|chọn (?:1 |một )?(?:mã )?máy|任意の設備', question, re.I):
            return [(name, ToolResult('Không có ánh xạ máy từ Lot; cần mã máy.', status='UNAVAILABLE'))]
        period = re.search(r'([0-9]{1,3})\s*(?:ngày|日)', question)
        days = int(period[1]) if period else 7
        if not 1 <= days <= 31:
            return [(name, ToolResult('Khoảng mẫu chỉ hỗ trợ 1–31 ngày.', status='PARTIAL'))]
        chosen = await safe_read(pick_machine, days)
        if not chosen:
            return [(name, ToolResult('Không đọc được mốc MMS.', status='UNAVAILABLE'))]
        machine, end = chosen
        if match:
            machine = match[1].rstrip('.')
        if not machine:
            return [(name, ToolResult('Không xác định được máy mẫu.', status='UNAVAILABLE'))]
        start = end - timedelta(days=days - 1)
        calls = [(name, {'machine_id': machine})]
        if re.search(r'dừng|downtime|停止', question, re.I):
            calls.append(('mms_get_downtime', dict(machine_id=machine, from_date=str(start), to_date=str(end))))
        if re.search(r'vật tư|material|資材|部品', question, re.I):
            for month in sorted({start.strftime('%Y-%m'), end.strftime('%Y-%m')}):
                calls.append(('mms_get_material_usage', dict(machine_id=machine, month=month)))
        results = await asyncio.gather(*(dispatch(n, args) for n, args in calls))
        steps = []
        for (n, args), result in zip(calls, results):
            result.text = f'Máy mẫu độc lập {machine}, bộ lọc {json.dumps(args)}: {result.text}'
            if 'month' in args:
                result.text += ' Vật tư chỉ có theo tháng, không phải riêng kỳ ngày yêu cầu.'
                if result.status == 'VERIFIED':
                    result.status, result.unverified = 'PARTIAL', True
            steps.append((n, result))
        return steps

    async def public():
        if not web_requested:
            return []
        if 'web_search' not in allowed:
            return [('web_search', ToolResult('Tìm web chưa sẵn sàng.', status='UNAVAILABLE'))]
        query = PUBLIC_QUERY if re.search(r'dừng|downtime|oee|停止', question, re.I) else (
            'manufacturing production lot traceability inventory management best practices')
        return [('web_search', await dispatch('web_search', {'question': query}))]

    groups = await asyncio.gather(business(), maintenance(), public(), return_exceptions=True)
    steps = []
    for name, group in zip(('mes_data', 'mms_get_machine_current_state', 'web_search'), groups):
        if isinstance(group, Exception):
            steps.append((name, ToolResult('Không truy vấn được nguồn này.', status='UNAVAILABLE')))
        else:
            steps.extend(group)
    warehouse = {code for name, r in steps if name == 'lookup_work_links'
                 for code in r.details.get('items', [])}
    materials = {code for name, r in steps if name == 'mms_get_material_usage'
                 for code in r.material_ids}
    if warehouse and materials:
        shared = sorted(warehouse & materials)
        summary = ('Trùng mã trong mẫu: ' + ', '.join(shared) if shared else
                   'Không thấy mã trùng trong phần dữ liệu đã đọc.')
        steps.append(('lookup_work_links', ToolResult(
            summary + ' Chưa xác minh cùng vật tư hay đơn vị; không suy ra máy đã xử lý Lot.',
            status='UNVERIFIED')))
    return steps
