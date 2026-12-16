"""Dependency planning for an explicit single production lot → inventory request."""
import asyncio
import re
import sqlite3
from dataclasses import dataclass

from src.api import work_links
from src.api.work_agent import ToolResult
from src.integrations.mes_wms_database import MesWmsDatabase

_CODE = r'([A-Za-z0-9][A-Za-z0-9_.-]{0,127})'
_LOT = re.compile(r'(?:\blot\b|\blô\b|ロット)\s*[:#]?\s*' + _CODE, re.I)
_MACHINE = re.compile(r'(?:\bmáy\b|\bmachine\b|設備|機台)\s*[:#]?\s*' + _CODE, re.I)


@dataclass(frozen=True)
class InventoryPlan:
    lot: str
    machine: str | None
    needs_machine: bool


def plan_for(question: str, allowed: set[str]) -> InventoryPlan | None:
    if not {'mes_data', 'wms_inventory'} <= allowed:
        return None
    text = question.casefold()
    if not all(domain in text for domain in ('mes', 'wms')):
        return None
    if not re.search(r'tồn|còn bao nhiêu|在庫', text):
        return None
    # Leave distinct item queries, multiple lots and historical movement to normal tools.
    if re.search(r'mã vật tư\s+[a-z0-9]*[0-9]|item_code|giao dịch|lịch sử|xuất nhập|入出庫|履歴|không tra(?! được)|不要', text):
        return None
    lots = {v.rstrip('.') for v in _LOT.findall(question) if re.search(r'[0-9_-]', v)}
    if len(lots) != 1:
        return None
    needs_machine = 'mms' in text and bool(re.search(r'trạng thái|tình trạng|状態|稼働状況', text))
    machines = {v.rstrip('.') for v in _MACHINE.findall(question) if re.search(r'[0-9_-]', v)}
    if len(machines) > 1:
        return None
    machine = next(iter(machines), None) if needs_machine and 'mms_get_machine_current_state' in allowed else None
    return InventoryPlan(lots.pop(), machine, needs_machine)


async def resolve_lot(lot: str) -> ToolResult:
    try:
        code = await asyncio.wait_for(asyncio.to_thread(work_links.product_for_lot, lot), 7)
    except (OSError, sqlite3.Error, asyncio.TimeoutError, ValueError):
        return ToolResult('MES không khả dụng; chưa tra WMS.', status='UNAVAILABLE')
    if not code:
        return ToolResult('Không tìm thấy Lot trong MES; chưa tra WMS.', status='NOT_FOUND')
    return ToolResult(f'Lot {lot}: mã sản phẩm MES {code}. Không dùng mã này để tra WMS.',
                      [{'title': 'MES · Lot → product_id', 'type': 'database'}],
                      details={'product_id': code})


async def resolve_materials(lot: str) -> ToolResult:
    try:
        result = await asyncio.wait_for(asyncio.to_thread(work_links.audit_for_lot, lot), 7)
    except (OSError, sqlite3.Error, asyncio.TimeoutError, ValueError):
        result = {}
    if result.get('status') != 'ok':
        return ToolResult('Nhật ký kho không khả dụng, không đối chiếu được vật tư.', status='UNAVAILABLE')
    codes = [code for code in result['items'] if isinstance(code, str)
             and re.fullmatch(_CODE, code) and MesWmsDatabase._extract_code_after(
                 'item code ' + code, MesWmsDatabase.ITEM_LABEL) == code]
    if result.get('origin') == 'D_MATERIAL':
        return ToolResult('Đối chiếu một phần: mã vật tư ghi nhận trong MES trùng mã tồn WMS: '
                          + (', '.join(codes) or 'không có mã dùng được')
                          + '. Không có nhật ký giao dịch; không phải tồn riêng của Lot.',
                          [{'title': 'MES · D_MATERIAL → WMS · ITEM_CODE', 'type': 'database',
                            'data_as_of': result.get('data_as_of')}], status='PARTIAL', details={'items': codes})
    partial = result.get('incomplete') or len(codes) != len(result['items'])
    source = {'title': 'WMS · production_lot_id → trans_id → item_code',
              'type': 'database', 'data_as_of': result.get('data_as_of')}
    if not codes:
        return ToolResult('Không có mã vật tư dùng được trong nhật ký; không đối chiếu được tồn kho.',
                          [source], status='PARTIAL' if result['rows'] else 'NOT_FOUND')
    return ToolResult('Mã vật tư trên đầu giao dịch WMS: ' + ', '.join(codes)
                      + ('. Chỉ đối chiếu một phần.' if partial else ''), [source],
                      status='PARTIAL' if partial else 'UNVERIFIED', details={'items': codes})
