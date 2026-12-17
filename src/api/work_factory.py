"""Private Work report. One production lot, separate evidence per source."""

import asyncio
from contextlib import closing, contextmanager
from decimal import Decimal, localcontext
import json
import re
import sqlite3

from src.api import work_links as links
from src.api.work_agent import Tool, ToolResult

TOOLS = (
    Tool(
        "factory_lot_report",
        "Báo cáo Lot MES đã biết: máy, so mã MMS, QA/QMS MSM/MSA, BOM, WIP, kế hoạch, vật tư và nhật ký WMS. Không suy kết luận QA.",
        arg="lot",
        argument_schema={
            "type": "object",
            "properties": {"lot": {"type": "string"}},
            "required": ["lot"],
            "additionalProperties": False,
        },
    ),
    Tool(
        "factory_stock_scenario",
        "Kịch bản thiếu vật tư theo một mã, một kho công đoạn và demand là nhu cầu/ngày, days là số ngày (1–365, mặc định 1); nếu chỉ có tổng thì days=1. Không tự dựng nhu cầu hay đơn vị.",
        arg="item",
        argument_schema={
            "type": "object",
            "properties": {
                **{
                    k: {"type": "string"} for k in ("item", "process", "demand", "unit")
                },
                "days": {"type": "integer", "minimum": 1, "maximum": 365},
            },
            "required": ["item", "process", "demand", "unit"],
            "additionalProperties": False,
        },
    ),
)


@contextmanager
def pair():
    mes = links.MesDatabase.from_env()
    wms = links.MesWmsDatabase.from_env()
    if not mes or not wms:
        raise ValueError("disabled")
    with closing(links._read(wms.db_path)) as db:
        if not links.wms.validate_snapshot_connection(db)["compatible"]:
            raise ValueError("incompatible")
        db.execute(
            "ATTACH DATABASE ? AS prod", (mes.db_path.resolve().as_uri() + "?mode=ro",)
        )
        metadata = dict(db.execute("SELECT key,value FROM prod.schema_metadata"))
        stock = dict(db.execute("SELECT key,value FROM main.schema_metadata"))
        if (
            not metadata.get("batch_id")
            or not metadata.get("target")
            or any(stock.get(k) != metadata[k] for k in ("batch_id", "target"))
        ):
            raise ValueError("different batches")
        db.row_factory = sqlite3.Row
        yield (
            db,
            metadata,
            {
                r[0]
                for r in db.execute(
                    "SELECT name FROM prod.sqlite_master WHERE type='table'"
                )
            },
        )


def report(lot):
    with pair() as (db, meta, tables):
        row = db.execute(
            """SELECT l.product_id,l.route_id,v.total_error_qty FROM prod.lots l
            JOIN prod.v_lot_error_summary v USING(lot_pk) WHERE l.lot_id=?""",
            (lot,),
        ).fetchone()
        if not row:
            return None
        product, route, errors = row
        out = dict(
            lot=lot,
            product=product,
            imported_at=meta.get("imported_at"),
            errors=errors,
            truncated=[],
            counts={},
        )

        def records(name, sql, params, limit=20):
            rows = db.execute(sql + " LIMIT ?", (*params, limit + 1)).fetchall()
            out['counts'][name] = len(rows)
            if len(rows) > limit:
                out['counts'][name] = db.execute('SELECT COUNT(*) FROM (' + sql + ')', params).fetchone()[0]
                out["truncated"].append(name)
            return [{k.lower(): r[k] for k in r.keys()} for r in rows[:limit]]

        machines = records(
            "machines",
            """SELECT DISTINCT machine_id FROM prod.lot_machines
            WHERE lot_id=? AND route_id=? ORDER BY machine_id""",
            (lot, route),
            40,
        )
        out["machines"] = [r["machine_id"] for r in machines if r["machine_id"]]
        for source in ("machine", "qa_msm", "qa_msa"):
            out[source] = None
            if "ops_" + source in tables:
                out[source] = [
                    m
                    for m in out["machines"]
                    if db.execute(
                        f"SELECT 1 FROM prod.ops_{source} WHERE machine_id=? LIMIT 1",
                        (m,),
                    ).fetchone()
                ]
        out["materials"] = records(
            "materials",
            """SELECT m.process_id,m.material_id,m.material_qty AS qty_raw,
            m.process_warehouse_id, b.quantity_decimal AS stock_if_warehouse_matches
            FROM prod.lot_materials m LEFT JOIN main.v_wms_current_balance_by_process_item b
            ON m.material_id=b.item_code AND m.process_warehouse_id=b.process_id
            WHERE m.lot_id=? AND m.route_id=? ORDER BY m.id""",
            (lot, route),
        )
        out['counts']['material_codes'] = db.execute(
            'SELECT COUNT(DISTINCT material_id) FROM prod.lot_materials WHERE lot_id=? AND route_id=?',
            (lot, route)).fetchone()[0]
        out['counts']['materials_with_stock'] = db.execute(
            """SELECT COUNT(DISTINCT m.material_id) FROM prod.lot_materials m
            WHERE m.lot_id=? AND m.route_id=? AND EXISTS (SELECT 1 FROM
            main.v_wms_current_balance_by_process_item w WHERE w.item_code=m.material_id)""",
            (lot, route)).fetchone()[0]
        out['bom_mes_wms'] = None
        out["bom"] = None
        if {"ops_bom", "ops_versions"} <= tables:
            matched = records('bom_mes_wms', """SELECT DISTINCT b.code FROM prod.ops_bom b
                JOIN prod.ops_versions v ON b.product=v.product AND b.version=v.version
                JOIN prod.lot_materials m ON m.material_id=b.code
                WHERE b.product=? AND m.lot_id=? AND m.route_id=? AND EXISTS (
                SELECT 1 FROM main.v_wms_current_balance_by_process_item w WHERE w.item_code=b.code)
                ORDER BY b.code""", (product,lot,route))
            out['bom_mes_wms'] = [r['code'] for r in matched]
            out["bom"] = records(
                "bom",
                """SELECT b.code,b.version,b.qty,b.layer FROM prod.ops_bom b
                JOIN prod.ops_versions v ON b.product=v.product AND b.version=v.version
                WHERE b.product=? ORDER BY b.code,b.layer""",
                (product,),
            )
        out["consumption"] = None
        if (
            out["bom"] is not None
            and "ops_units" in tables
            and not set(out["truncated"]) & {"materials", "bom"}
        ):
            out["consumption"] = []
            for code in sorted({b["code"] for b in out["bom"] if b["code"]}):
                actual = [
                    m["qty_raw"] for m in out["materials"] if m["material_id"] == code
                ]
                baseline = [b["qty"] for b in out["bom"] if b["code"] == code]
                units = db.execute(
                    "SELECT DISTINCT unit FROM prod.ops_units WHERE code=?", (code,)
                ).fetchall()
                if not actual or len(units) != 1 or not units[0][0]:
                    continue

                def single(values):
                    return (
                        values[0]
                        if len(values) == 1
                        and re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", values[0] or "")
                        else None
                    )

                out["consumption"].append(
                    dict(
                        code=code,
                        unit=units[0][0],
                        observed_qty=single(actual),
                        approved_qty=single(baseline),
                        observations=len(actual),
                    )
                )
        for name, sql, args in (
            (
                "transactions",
                "SELECT DISTINCT trans_id,code,stamp FROM prod.ops_transactions WHERE lot=? ORDER BY stamp DESC",
                (lot,),
            ),
            (
                "wip",
                "SELECT process,checked,m2,boards,sheets,pieces FROM prod.ops_wip WHERE lot=? AND product=? ORDER BY rowid",
                (lot, product),
            ),
            (
                "plan",
                "SELECT version,created FROM prod.ops_plan WHERE product=? ORDER BY created DESC",
                (product,),
            ),
        ):
            out[name] = records(name, sql, args) if "ops_" + name in tables else None
        return out


def scenario(item, process, demand, unit, days=1):
    if type(days) is not int or not 1 <= days <= 365:
        raise ValueError("invalid horizon")
    if (
        not re.fullmatch(r"[0-9]{1,14}(?:\.[0-9]{1,8})?", demand)
        or Decimal(demand) <= 0
    ):
        raise ValueError("invalid demand")
    with pair() as (db, meta, tables):
        if "ops_units" not in tables:
            raise ValueError("missing units")
        units = [
            r[0]
            for r in db.execute("SELECT unit FROM prod.ops_units WHERE code=?", (item,))
        ]
        if units != [unit] or not unit.strip():
            raise ValueError("unit not confirmed")
        row = db.execute(
            """SELECT quantity_decimal,latest_update FROM main.v_wms_current_balance_by_process_item
                            WHERE item_code=? AND process_id=?""",
            (item, process),
        ).fetchone()
        if not row:
            return None
        with localcontext() as ctx:
            ctx.prec = 64
            total = Decimal(demand) * days
            stock = Decimal(row[0])
            return dict(
                item=item,
                process=process,
                stock=row[0],
                as_of=row[1],
                unit=unit,
                daily_demand=demand,
                days=days,
                total=str(total),
                shortfall=str(max(Decimal("0"), total - stock)),
                full_days_covered=min(days, int(stock // Decimal(demand))),
            )


async def run(args, ctx):
    if ctx.is_guest:
        return ToolResult("Chỉ dành cho nhân viên.", status="DENIED")
    if not all(
        isinstance(v, str) and 0 < len(v) <= 128 and v == v.strip()
        for k, v in args.items()
        if k != "days"
    ):
        return ToolResult("Tham số không hợp lệ.", status="ERROR")
    is_lot = set(args) == {"lot"}
    if not is_lot and set(args) - {"days"} != {"item", "process", "demand", "unit"}:
        return ToolResult("Thiếu tham số.", status="ERROR")
    try:
        data = await asyncio.to_thread(report if is_lot else scenario, **args)
    except (ValueError, OSError, sqlite3.Error):
        return ToolResult(
            "Không tính: kiểm tra snapshot, mã, nhu cầu và đơn vị. Không coi là 0.",
            status="UNAVAILABLE",
        )
    if data is None:
        return ToolResult("Không tìm thấy trong phạm vi dữ liệu.", status="NOT_FOUND")
    if is_lot:
        text = (
            "Báo cáo Lot. counts là tổng trước giới hạn, truncated liệt kê phần rút gọn; bom_mes_wms chỉ là các mã trùng ba nguồn. null: chưa có nguồn; []: không thấy trong phạm vi. machines là mã MES; machine, qa_msm và qa_msa chỉ là mã trùng MMS/QMS, không xác nhận cùng máy hay đạt QA. "
            "WIP và nhật ký chỉ trong 7 ngày theo bộ lọc nguồn; không khẳng định giao dịch hoàn tất hay tồn riêng Lot. "
            "BOM theo phiên bản duyệt hiện có, không nhất thiết áp dụng lúc chạy Lot. plan chỉ là phiên bản; không suy số lượng. Không cộng lượng thô. consumption chỉ đặt cạnh nhau lượng ghi nhận và định mức cùng mã, chưa xác nhận cùng cơ sở tính hay mức vượt."
        )
    else:
        text = "Kịch bản giả định cùng đơn vị với danh mục MES; chưa xác minh UOM kho. Dự phóng theo nhu cầu cố định người dùng cung cấp, chưa tính giữ chỗ hay nhập hàng."
    return ToolResult(
        text + "\n" + json.dumps(data, ensure_ascii=False),
        [
            {
                "title": "MES · WMS · đối chiếu theo Lot"
                if is_lot
                else "Kịch bản tồn WMS",
                "type": "database",
            }
        ],
        status="PARTIAL",
    )
