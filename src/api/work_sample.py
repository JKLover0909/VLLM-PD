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


def machine_evidence(days):
    """Use only actual states and the requested MMS window, never infer uptime."""
    client = work_mms._client()
    try:
        end = client.get_anchor().as_of_date
        def read(slug, **kwargs):
            try:
                return client.fetch_all(slug, **kwargs)
            except Exception:
                return []
        states = {r['machine_id'] for r in read('machine-current-state')
                  if r.get('machine_id') and (r.get('state_code') is not None or r.get('state_name'))}
        down = {r['machine_id'] for r in read('downtime-reason-daily',
                from_date=str(end - timedelta(days=days-1)), to_date=str(end)) if r.get('machine_id')} if days else set()
        return states, down
    finally:
        client.s.close()


def best_coverage(candidates, question, catalog, states, down):
    """Rank only visible same-batch candidates. Scores describe evidence, never risk."""
    from src.api.work_factory import pair
    with pair() as (db, _, tables):
        if not {'lot_materials','lot_machines'} <= tables:
            return candidates
        scores = {lot: 0 for lot in candidates}
        def award(points, sql):
            for lot, in db.execute(sql):
                if lot in scores:
                    scores[lot] += points
        if re.search(r'bom|định mức|部品表',question,re.I) and {'ops_bom','ops_versions'} <= tables:
            approved = ''' FROM prod.lots l JOIN prod.ops_versions v ON l.product_id=v.product
                JOIN prod.ops_bom b ON b.product=v.product AND b.version=v.version'''
            award(30, 'SELECT DISTINCT l.lot_id'+approved)
            award(30, 'SELECT DISTINCT l.lot_id'+approved+'''
                JOIN prod.lot_materials m ON m.lot_id=l.lot_id AND m.route_id=l.route_id AND m.material_id=b.code
                WHERE EXISTS (SELECT 1 FROM main.v_wms_current_balance_by_process_item w WHERE w.item_code=b.code)''')
        if 'ops_plan' in tables and re.search(r'kế hoạch|計画',question,re.I):
            award(25,'SELECT DISTINCT l.lot_id FROM prod.lots l JOIN prod.ops_plan p ON p.product=l.product_id')
        if 'ops_wip' in tables and re.search('wip|仕掛',question,re.I):
            award(15,'SELECT DISTINCT l.lot_id FROM prod.lots l JOIN prod.ops_wip w ON w.lot=l.lot_id AND w.product=l.product_id')
        if re.search('QA|QMS|品質',question,re.I):
            for t in ('ops_qa_msm','ops_qa_msa'):
                if t in tables:
                    award(10, f'''SELECT DISTINCT l.lot_id FROM prod.lots l JOIN prod.lot_machines m USING(lot_id,route_id)
                                  JOIN prod.{t} q ON q.machine_id=m.machine_id''')
        if catalog:
            best = {}
            for lot, code in db.execute('SELECT DISTINCT l.lot_id,m.machine_id FROM prod.lots l JOIN prod.lot_machines m USING(lot_id,route_id)'):
                if lot in scores and code in catalog:
                    best[lot] = max(best.get(lot,0), 20*(code in states)+25*(code in down))
            if best:
                scores = {lot: scores[lot]+weight for lot,weight in best.items()}
        highest = max(scores.values())
        return {lot for lot,score in scores.items() if score==highest}


def public_queries(question):
    # Classify locally. No part of a private question is interpolated into a query.
    if re.search(r'\bpcb\b|プリント基板',question,re.I):
        queries = ['PCB manufacturing production disruption risk management process FMEA quality control']
        if re.search('vật tư|vật liệu|tồn|bom|在庫',question,re.I):
            queries.append('PCB manufacturing material traceability inventory shortage prevention')
        if re.search('máy|thiết bị|dừng|downtime|oee|設備|停止',question,re.I):
            queries.append('PCB manufacturing equipment downtime preventive maintenance OEE')
        return queries
    return [PUBLIC_QUERY if re.search(r'dừng|downtime|oee|停止',question,re.I) else
            'manufacturing production lot traceability inventory management best practices']


def finish_sample(answer, references, ja):
    # No business risk matrix is configured for this flow.
    replacement = 'リスク評価に必要な根拠が不足しています。' if ja else 'Chưa đủ tiêu chí để xếp mức rủi ro sản xuất.'
    answer = re.sub(r'(?im)^[^\n]{0,15}(?:mức(?: độ)? rủi ro|rủi ro tổng (?:quan|thể)|リスクレベル)[^\n]{0,55}(?:cao|trung bình|thấp|高い|中程度|低い)[^\n]*$', replacement, answer)
    missing = []
    for topic,url in references:
        if url not in answer and url not in [u for _,u in missing]:
            missing.append((topic,url))
    if missing:
        answer += '\n\n' + ('**検索した参考資料**' if ja else '**Nguồn web đã tra cứu theo chủ đề**')
        answer += ''.join(f'\n- {label}: {url}' for label,url in missing)
    return answer


def pick_lot(catalog=None, question='', states=frozenset(), down=frozenset()):
    mes = MesDatabase.from_env()
    if not mes or not mes.available:
        return ToolResult('MES chưa có snapshot.', status='UNAVAILABLE')
    try:
        candidates = linked_lots()
    except (OSError, sqlite3.Error, ValueError):
        candidates = set()
    if candidates and question:
        try:
            candidates = best_coverage(candidates, question, catalog, states, down)
        except (OSError, sqlite3.Error, ValueError):
            pass  # Older snapshots do not have the same-batch extension.
    with closing(links._read(mes.db_path)) as db:
        if candidates and catalog and not question and db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='lot_machines'").fetchone():
            common = {lot for lot, code in db.execute('''SELECT DISTINCT l.lot_id,m.machine_id
                FROM lots l JOIN lot_machines m USING(lot_id,route_id)
                JOIN v_lot_error_summary v USING(lot_pk)''') if code in catalog}
            candidates = candidates & common or candidates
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


def machine_catalog():
    client = work_mms._client()
    try:
        return {r['machine_id'] for r in client.fetch_all('machines') if links._valid_code(r.get('machine_id'))}
    finally:
        client.s.close()


def lot_machine(lot, catalog=None, states=frozenset(), down=frozenset()):
    """Candidate only. Require an exact match in the MMS catalog and a visible MES Lot."""
    mes = MesDatabase.from_env()
    if not mes or not mes.available:
        return None
    with closing(links._read(mes.db_path)) as db:
        observed = db.execute("""SELECT m.machine_id FROM lot_machines m
            JOIN lots l USING(lot_id,route_id) JOIN v_lot_error_summary v USING(lot_pk)
            WHERE l.lot_id=? GROUP BY m.machine_id
            ORDER BY MAX(m.confirm_time_date) DESC,m.machine_id LIMIT 100""", (lot,)).fetchall()
    if not observed:
        return None
    if catalog is None:
        catalog = machine_catalog()
    matches = (code for code, in observed if code in catalog and links._valid_code(code))
    return max(matches, key=lambda code: 20*(code in states)+25*(code in down), default=None)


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

    catalog = None
    states, down = set(), set()
    period = re.search(r'([0-9]{1,3})\s*(?:ngày|日)', question)
    days = int(period[1]) if period else 7
    needs_down = bool(re.search(r'dừng|downtime|停止', question, re.I))
    if ('factory_lot_report' in allowed and 'mms_get_machine_current_state' in allowed
            and 'mms' in question.casefold() and not re.search(r'độc lập|独立', question, re.I)):
        catalog, observations = await asyncio.gather(safe_read(machine_catalog),
            safe_read(machine_evidence, days if needs_down and 1<=days<=31 else 0))
        states, down = observations or (set(), set())
    mes = (await safe_read(pick_lot, catalog, question, states, down)
           if 'factory_lot_report' in allowed else await safe_read(pick_lot))

    async def business():
        if not mes:
            return [('mes_data', ToolResult('Không đọc được snapshot MES.', status='UNAVAILABLE'))]
        steps = [('mes_data', mes)]
        if not mes.details.get('lot'):
            return steps
        if 'factory_lot_report' in allowed:
            steps.append(('factory_lot_report', await dispatch('factory_lot_report', {'lot': mes.details['lot']})))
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
        candidate = None
        if not match and mes and mes.details.get('lot') and not re.search(r'độc lập|独立', question, re.I):
            candidate = await safe_read(lot_machine, mes.details['lot'], catalog, states, down)
        if not candidate and not match and not re.search(r'máy\s+(?:bất k[ỳì]|mẫu|ngẫu nhiên)|chọn (?:1 |một )?(?:mã )?máy|任意の設備', question, re.I):
            return [(name, ToolResult('Không có ánh xạ máy từ Lot; cần mã máy.', status='UNAVAILABLE'))]
        if not 1 <= days <= 31:
            return [(name, ToolResult('Khoảng mẫu chỉ hỗ trợ 1–31 ngày.', status='PARTIAL'))]
        chosen = await safe_read(pick_machine, days)
        if not chosen:
            return [(name, ToolResult('Không đọc được mốc MMS.', status='UNAVAILABLE'))]
        machine, end = chosen
        if match:
            machine = match[1].rstrip('.')
        elif candidate:
            machine = candidate
        if not machine:
            return [(name, ToolResult('Không xác định được máy mẫu.', status='UNAVAILABLE'))]
        start = end - timedelta(days=days - 1)
        calls = [(name, {'machine_id': machine})]
        if re.search(r'dừng|downtime|停止', question, re.I):
            calls.append(('mms_get_downtime', dict(machine_id=machine, from_date=str(start), to_date=str(end))))
        if re.search(r'vật tư bảo trì|vật tư MMS|maintenance material|保全部品|保守部品', question, re.I):
            for month in sorted({start.strftime('%Y-%m'), end.strftime('%Y-%m')}):
                calls.append(('mms_get_material_usage', dict(machine_id=machine, month=month)))
        results = await asyncio.gather(*(dispatch(n, args) for n, args in calls))
        steps = []
        for (n, args), result in zip(calls, results):
            label = 'Mã máy ghi nhận MES trùng MMS (chưa xác minh thiết bị)' if candidate else 'Máy mẫu độc lập'
            result.text = f'{label} {machine}, bộ lọc {json.dumps(args)}: {result.text}'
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
        queries = public_queries(question)
        results = await asyncio.gather(*(dispatch('web_search', {'question':q}) for q in queries), return_exceptions=True)
        steps = []
        for query, result in zip(queries, results):
            if isinstance(result, Exception):
                result = ToolResult('Không truy vấn được nguồn web.', status='UNAVAILABLE')
            topic = 'FMEA' if 'FMEA' in query else 'OEE' if 'OEE' in query else 'Traceability'
            result.details['topic'] = topic
            result.text = topic + ': ' + result.text
            steps.append(('web_search',result))
        return steps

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
