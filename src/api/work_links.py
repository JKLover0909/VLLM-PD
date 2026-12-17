"""Provisional Work links: count exact keys, never infer a business join."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import re
from contextlib import closing
from pathlib import Path
from time import monotonic

from src.api import config
from src.api.work_agent import Backend, Tool, ToolResult
from src.integrations import mes_wms_contract as wms
from src.integrations.mes_database import MesDatabase
from src.integrations.mes_wms_database import MesWmsDatabase


_GAPS = {
    "machine_id": (
        "Ưu tiên mã máy ghi nhận trên Lot MES; nếu thiếu bảng thì dùng công đoạn "
        "được cấu hình; không chứng minh máy đã xử lý Lot."
    ),
    "line_id": (
        "Mã chuyền MES hoặc ánh xạ tĩnh; "
        "không suy chuyền từ route_id hay process_id."
    ),
    "department_code": (
        "HR chỉ có nhãn department, không có mã phòng ban chuẩn. "
        "Số dòng danh bạ không xác nhận liên kết với bộ phận hệ khác."
    ),
    "material_id": (
        "Đối chiếu mã vật tư đã dùng trong tháng MMS với mã tồn WMS hiện tại. "
        "Trùng mã chưa chứng minh cùng vật tư hay đơn vị. Không cộng, trừ hoặc so số lượng."
    ),
    "item_code": (
        "Mã sản phẩm MES và mã vật tư WMS chưa có danh mục đối chiếu. "
        "Chỉ đếm Lot MES và dòng tồn hiện tại hợp lệ WMS, không cộng tồn."
    ),
    "lot_no": (
        "Chỉ so Lot sản xuất MES với Lot sản xuất trong nhật ký thô WMS; "
        "không phải Lot vật tư, tồn hiện tại hay giao dịch đã hoàn tất."
    ),
}

LINKS_TOOLS = (Tool(
    name="lookup_work_links",
    description=(
        "Đối chiếu chính xác một mã giữa các nguồn nội bộ. Chỉ dùng mã "
        "đã có, giữ nguyên chữ hoa/thường. Dùng material_id và month YYYY-MM cho "
        "vật tư bảo trì MMS ↔ WMS, lot_no cho Lot MES ↔ nhật ký WMS. "
        "Không dùng product_id MES làm mã vật tư. Liên kết chưa kiểm chứng."
    ),
    arg="value",
    guest_allowed=False,
    argument_schema={
        "type": "object",
        "properties": {
            "key": {"type": "string", "enum": list(_GAPS)},
            "month": {"type": "string", "description": "YYYY-MM, bắt buộc chỉ với material_id"},
            "value": {"type": "string", "minLength": 1, "maxLength": 128},
        },
        "required": ["key", "value"],
        "additionalProperties": False,
    },
),)


def _read(path: Path):
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True,
                         timeout=1)
    deadline = monotonic() + 5
    db.set_progress_handler(lambda: monotonic() >= deadline, 10000)
    db.execute("PRAGMA query_only = ON")
    db.execute("BEGIN")  # Same snapshot for validation, provenance and count.
    return db


def _source(scope, field, dataset):
    return {
        "title": f"{scope.upper()} · {dataset}.{field}",
        "type": "database", "source_scope": scope, "field": field,
        "dataset": dataset, "status": "unavailable", "unverified": True,
    }


def product_for_lot(lot: str) -> str | None:
    """One exact production lot, using the same filtered view as MES details."""
    snapshot = MesDatabase.from_env()
    if snapshot is None:
        raise ConnectionError("MES disabled")
    with closing(_read(snapshot.db_path)) as db:
        row = db.execute(
            "SELECT product_id FROM v_lot_error_summary WHERE lot_id COLLATE BINARY = ?",
            (lot,),
        ).fetchone()
    return row[0] if row else None


def _mes(key, value):
    if key in ("machine_id", "line_id"):
        source = _source("mes", "process_id", "v_lot_process_steps")
        source.update(mapping="static", process_ids=list(value))
        placeholders = ",".join("?" for _ in value)
        sql = ("SELECT COUNT(*) FROM v_lot_process_steps "
               f"WHERE process_id COLLATE BINARY IN ({placeholders})")
        params = value
    else:
        field = "lot_id" if key == "lot_no" else "product_id"
        source = _source("mes", field, "v_lot_error_summary")
        sql = ("SELECT COUNT(*) FROM v_lot_error_summary "
               f"WHERE {field} COLLATE BINARY = ?")
        params = (value,)
    snapshot = MesDatabase.from_env()
    if snapshot is None:
        return dict(source, status="disabled")
    with closing(_read(snapshot.db_path)) as db:
        stamp = db.execute(
            "SELECT value FROM schema_metadata WHERE key='imported_at'"
        ).fetchone()
        rows = db.execute(sql, params).fetchone()[0]
        return dict(source, status="ok", rows=rows,
                    imported_at=stamp[0] if stamp else None)


def matched_materials(db, lot=None):
    """Exact material codes in the same approved Oracle batch, not a movement log."""
    meta = dict(db.execute('SELECT key,value FROM schema_metadata'))
    if meta.get('source_schema') != 'MES_WMS' or not meta.get('batch_id'):
        return []
    mes = MesDatabase.from_env()
    if not mes or not mes.available:
        return []
    db.execute('ATTACH DATABASE ? AS production', (mes.db_path.resolve().as_uri() + '?mode=ro',))
    other = dict(db.execute('SELECT key,value FROM production.schema_metadata'))
    if any(other.get(k) != meta[k] for k in ('target', 'batch_id')):
        return []
    query = """SELECT DISTINCT l.lot_id, m.material_id
        FROM production.lot_materials m JOIN production.lots l USING(lot_id,route_id)
        JOIN production.v_lot_error_summary v ON v.lot_pk=l.lot_pk
        JOIN main.v_wms_current_balance_by_process_item b ON b.item_code=m.material_id
        WHERE b.quantity_valid=1"""
    if lot is None:
        return [r[0] for r in db.execute('SELECT DISTINCT lot_id FROM (' + query + ') ORDER BY lot_id LIMIT 500')]
    return [r[1] for r in db.execute(query + ' AND l.lot_id=? ORDER BY m.material_id LIMIT 5', (lot,))]


def audit_for_lot(lot):
    return _warehouse("lot_no", lot, include_items=True)


def _warehouse(key, value, *, include_items=False):
    if key == "lot_no":
        # The audit view exposes item_lot_id, NOT the production lot key.
        # Fixed aggregate only; no raw details reach Work.
        source = _source("wms", "production_lot_id", wms.DATASET_AUDIT)
        sql = ("SELECT COUNT(*) FROM wms_raw_transaction_details "
               "WHERE production_lot_id COLLATE BINARY = ?")
    else:
        source = _source("wms", "item_code", wms.DATASET_CURRENT)
        sql = ("SELECT COUNT(*) FROM v_wms_current_balance_by_process_item "
               "WHERE item_code COLLATE BINARY = ?")
    snapshot = MesWmsDatabase.from_env()
    if snapshot is None:
        return dict(source, status="disabled")
    with closing(_read(snapshot.db_path)) as db:
        if not wms.validate_snapshot_connection(db)["compatible"]:
            return dict(source, status="incompatible")
        status, state, stamp = db.execute(
            "SELECT status, source_state, source_as_of "
            "FROM wms_dataset_evidence WHERE dataset = ?",
            (source["dataset"],),
        ).fetchone()
        if status == "SUPPRESSED" or state != "PRESENT_NONEMPTY":
            if include_items:
                codes = matched_materials(db, value)
                if codes:
                    current = db.execute("SELECT source_as_of FROM wms_dataset_evidence WHERE dataset=? AND status!='SUPPRESSED'", (wms.DATASET_CURRENT,)).fetchone()
                    if current:
                        return dict(status='ok', origin='D_MATERIAL', items=codes[:4], rows=len(codes),
                                    incomplete=True, data_as_of=current[0])
            return dict(source, status="suppressed")
        rows = db.execute(sql, (value,)).fetchone()[0]
        if include_items:
            # Header trans_id is unique. Never read item_lot_id or detail.product_id as a SKU.
            records = db.execute("""
                SELECT DISTINCT NULLIF(h.item_code, '') AS code
                FROM wms_raw_transaction_details d
                LEFT JOIN wms_raw_transaction_headers h ON h.trans_id = d.trans_id
                WHERE d.production_lot_id COLLATE BINARY = ?
                ORDER BY code LIMIT 6
            """, (value,)).fetchall()
            codes = [r[0] for r in records if r[0] is not None]
            source.update(items=codes[:4], incomplete=len(records) != len(codes) or len(codes) > 4)
        return dict(source, status="ok", rows=rows, data_as_of=stamp,
                    dataset_status=status)


def _department(key, value):
    source = _source("hr", "department", "employees")
    with closing(_read(Path(config.EMPLOYEE_DIRECTORY_DB_PATH))) as db:
        rows = db.execute(
            "SELECT COUNT(*) FROM employees WHERE department COLLATE BINARY = ?",
            (value,),
        ).fetchone()[0]
        return dict(source, status="ok", rows=rows)


def _machine(key, value):
    from src.api import work_mms

    source = _source("mms", "machine_id", "machine-current-state")
    if not work_mms.configured():
        return dict(source, status="disabled")
    try:
        page = work_mms._client().get(
            "machine-current-state", machine_id=value, page_size=20,
        )
        items = page["items"]
        if page["total"] != len(items) or any(
            not isinstance(row.get("machine_id"), str) for row in items
        ):
            return dict(source, status="incomplete")
        rows = sum(row["machine_id"] == value for row in items)
        return dict(source, status="ok", rows=rows,
                    data_as_of=page.get("as_of_date"))
    except Exception:  # Never forward upstream diagnostics or payloads.
        return source


def _valid_code(value):
    return (isinstance(value, str) and 1 <= len(value) <= 128
            and value.isprintable() and value == value.strip())


def _material(month, value):
    from src.api import work_mms

    source = _source("mms", "material_id", "material-usage")
    source["month"] = month
    if not work_mms.configured():
        return dict(source, status="disabled")
    try:
        page = work_mms._client().get("material-usage", month=month,
                                      material_id=value, page_size=100)
        matches = sum(row.get("material_id") == value for row in page["items"])
        if page["total"] > len(page["items"]) and not matches:
            return dict(source, status="incomplete")
        return dict(source, status="ok", rows=matches, data_as_of=page.get("as_of_date"),
                    sampled=page["total"] > len(page["items"]))
    except Exception:
        return source


def _observed_machine(key, value):
    if key not in ('machine_id', 'line_id'):
        return None
    mes = MesDatabase.from_env()
    if not mes or not mes.available:
        return None
    with closing(_read(mes.db_path)) as db:
        if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='lot_machines'").fetchone():
            return None
        row = db.execute(f"""SELECT COUNT(*),COUNT(DISTINCT l.lot_id) FROM lot_machines m
            JOIN lots l USING(lot_id,route_id) JOIN v_lot_error_summary v USING(lot_pk)
            WHERE m.{key} COLLATE BINARY=?""", (value,)).fetchone()
        return dict(_source('mes', key, 'D_MACHINE'), status='ok', rows=row[0], lots=row[1])


def _lookup(key, value, mappings, month=None):
    sources, gaps = [], [_GAPS[key]]
    if key == "department_code":
        aliases = mappings.get(key, {})
        label = aliases.get(value, value) if isinstance(aliases, dict) else value
        queries = [("HR", _department, label if _valid_code(label) else value)]
    elif key == "material_id":
        queries = [("MMS", lambda _, code: _material(month, code), value),
                   ("WMS", _warehouse, value)]
    elif key in ("lot_no", "item_code"):
        queries = [("MES", _mes, value), ("WMS", _warehouse, value)]
    else:
        queries = [("MMS", _machine, value)] if key == "machine_id" else []
        table = mappings.get(key)
        codes = table.get(value) if isinstance(table, dict) else None
        try:
            observed = _observed_machine(key, value)
        except (OSError, sqlite3.Error):
            observed = None
        if observed:
            queries.append(('MES', lambda *_: observed, value))
        elif (isinstance(codes, (list, tuple)) and 1 <= len(codes) <= 10
                and all(_valid_code(code) for code in codes)):
            queries.append(("MES", _mes, tuple(dict.fromkeys(codes))))
        else:
            gaps.append(f"Không có ánh xạ tĩnh hợp lệ từ {key} tới MES.")

    for domain, query, argument in queries:
        try:
            source = query(key, argument)
        except (OSError, sqlite3.Error, ValueError):
            gaps.append(f"{domain}: không truy vấn được snapshot.")
            continue
        sources.append(source)
        if source["status"] != "ok":
            gaps.append(f"{domain}: {source['status']}; không coi là 0.")
        elif not source["rows"]:
            gaps.append(f"{domain}: không thấy mã chính xác trong phạm vi tra.")
    candidate = ((key == "material_id" or any(s["source_scope"] == "mes" for s in sources))
                 and len(sources) == len(queries) and all(s.get("rows") for s in sources))
    details = {"key": key, "candidate": candidate, "gaps": gaps}
    if month:
        details["month"] = month
    text = (
        "Đối chiếu chưa kiểm chứng. Số dòng theo từng nguồn độc lập; "
        "không kết luận cùng thực thể hoặc quan hệ nhân quả.\n"
        + json.dumps({**details, "sources": sources}, ensure_ascii=False)
    )
    status = "UNVERIFIED"
    if not sources or not any(s["status"] == "ok" for s in sources):
        status = "UNAVAILABLE"
    elif len(sources) < len(queries) or any(s["status"] != "ok" for s in sources):
        status = "PARTIAL"
    elif not any(s.get("rows") for s in sources):
        status = "NOT_FOUND"
    return ToolResult(text, sources, details=details, status=status)


def configured_mappings():
    path = Path(__file__).resolve().parents[2] / "config" / "work_links.json"
    try:
        mappings = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return mappings if isinstance(mappings, dict) else {}


def build_backends(*, mappings: dict | None = None) -> dict[str, Backend]:
    """Optional server-only {machine_id|line_id: {code: [MES process IDs]}}."""
    async def run(args, ctx):
        if ctx.is_guest:
            return ToolResult("Không có quyền truy cập.", status="DENIED")
        key, value = args.get("key"), args.get("value")
        month = args.get("month")
        fields = {"key", "value"}
        if key == "material_id":
            fields.add("month")
            if not isinstance(month, str) or not re.fullmatch(r"[0-9]{4}-(0[1-9]|1[0-2])", month):
                return ToolResult("Cần tháng sử dụng vật tư MMS dạng YYYY-MM.", status="ERROR")
        if (set(args) != fields or not isinstance(key, str)
                or key not in _GAPS or not _valid_code(value)):
            return ToolResult("Tham số không hợp lệ.", status="ERROR")
        return await asyncio.to_thread(_lookup, key, value, mappings or {}, month)

    return {LINKS_TOOLS[0].name: run}
