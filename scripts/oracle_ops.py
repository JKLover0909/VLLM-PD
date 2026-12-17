"""Optional Dev projections for the nightly Oracle staging job. No live paths."""

from __future__ import annotations

import argparse
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
import fcntl
import getpass
import json
import os
from pathlib import Path
import socket
import stat
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import oracle_stage as stage  # noqa: E402

# All identifiers are constants. Never accept arbitrary projection/query strings from users.
QUERIES = {
    "machine": ("machine_id", "SELECT DISTINCT MACHINE_ID FROM MES_MMS.MACHINE"),
    "qa_msm": ("machine_id", "SELECT DISTINCT MACHINE_ID FROM MES_QMS.MSM_MACHINE"),
    "qa_msa": ("machine_id", "SELECT DISTINCT MACHINE_ID FROM MES_QMS.MSA_MACHINE"),
    "bom": (
        "product code version qty layer",
        "SELECT PRODUCT_ID,CODE,VERSION,QTY_USE,LAYER FROM MES_DATA.BOM_DATA",
    ),
    "versions": (
        "product version",
        "SELECT PRODUCT_ID,APPROVED_VERSION FROM MES_DATA.BOM_MANAGER",
    ),
    "units": (
        "code unit",
        "SELECT MATERIAL_ID,MATERIAL_UNIT FROM MES_DATA.MATERIAL_LIST",
    ),
    "plan": (
        "product version created",
        "SELECT PRODUCT_ID,VERSION,CREATE_DATE FROM MES_DATA.PP_3M_CALC_PLAN_DETAIL",
    ),
    "wip": (
        "lot product process checked m2 boards sheets pieces",
        """SELECT LOT_ID,PRODUCT_ID,PROCESS_ID,CHECKING_TIME,M2,B_OK,S_OK,P_OK
        FROM MES_DATA.D_WIP WHERE CREATE_DATE >= SYSTIMESTAMP - INTERVAL '7' DAY""",
    ),
    "transactions": (
        "trans_id lot code stamp",
        """SELECT h.TRANS_ID,d.LOT_ID,h.ITEM_CODE,h.TRANS_DATE
        FROM MES_WMS.PW_TRANSACTION h JOIN MES_WMS.PW_TRANS_DETAIL d ON d.TRANS_ID=h.TRANS_ID
        WHERE h.TRANS_DATE >= SYSTIMESTAMP - INTERVAL '7' DAY AND d.LOT_ID IS NOT NULL""",
    ),
}


def extract(cursor):
    """Continue the core extract's read-only transaction. Never retain truncated tables."""
    data, errors = {}, {}
    deadline = time.monotonic() + 120
    for name, (_, sql) in QUERIES.items():
        try:
            if time.monotonic() >= deadline:
                raise TimeoutError()
            if name == "transactions":
                cursor.execute("""SELECT c.TABLE_NAME,c.COLUMN_NAME FROM ALL_IND_COLUMNS c
                    JOIN ALL_INDEXES i ON i.OWNER=c.INDEX_OWNER AND i.INDEX_NAME=c.INDEX_NAME
                    WHERE c.TABLE_OWNER='MES_WMS' AND c.COLUMN_POSITION=1 AND i.STATUS='VALID'
                    AND i.VISIBILITY='VISIBLE' AND c.TABLE_NAME IN ('PW_TRANSACTION','PW_TRANS_DETAIL')""")
                keys = set(cursor.fetchmany(500))
                if (
                    not {
                        ("PW_TRANSACTION", "TRANS_DATE"),
                        ("PW_TRANS_DETAIL", "TRANS_ID"),
                    }
                    <= keys
                ):
                    errors[name] = "index_not_confirmed"
                    continue
            cursor.execute(sql)
            records = []
            while True:
                if time.monotonic() >= deadline:
                    raise TimeoutError()
                page = cursor.fetchmany(500)
                if not page:
                    break
                if len(records) + len(page) > stage.LIMIT:
                    raise OverflowError()
                records.extend(
                    tuple(None if v is None else str(v) for v in row) for row in page
                )
            data[name] = records
        except Exception as exc:
            errors[name] = (
                getattr(exc.args[0], "full_code", type(exc).__name__)
                if exc.args
                else type(exc).__name__
            )
    return data, errors


def store(db, extension):
    data, errors = extension
    counts = {}
    for name, records in data.items():
        cols = QUERIES[name][0].split()
        db.execute(
            f"CREATE TABLE ops_{name} (" + ",".join(c + " TEXT" for c in cols) + ")"
        )
        db.executemany(
            f"INSERT INTO ops_{name} VALUES (" + ",".join("?" for _ in cols) + ")",
            records,
        )
        db.execute(
            f"CREATE INDEX idx_ops_{name} ON ops_{name}({'lot' if 'lot' in cols else cols[0]})"
        )
        counts[name] = len(records)
    common = {}
    for name in ("machine", "qa_msm", "qa_msa"):
        if name in data:
            common[name] = (
                db.execute(f"""SELECT COUNT(DISTINCT m.machine_id),COUNT(DISTINCT l.lot_id)
                FROM lot_machines m JOIN ops_{name} o USING(machine_id) JOIN lots l USING(lot_id,route_id)
                JOIN v_lot_error_summary v ON v.lot_pk=l.lot_pk""").fetchone()
            )
    return {
        "rows": counts,
        "unavailable": errors,
        "common_machine_codes_and_visible_lots": common,
    }


def summary(pair):
    """Counts at distinct visible Lot grain; optional source absence is not zero."""
    with closing(
        sqlite3.connect((pair / "mes.sqlite").resolve().as_uri() + "?mode=ro", uri=True)
    ) as db:
        db.execute(
            "ATTACH DATABASE ? AS stock",
            ((pair / "mes_wms.sqlite").resolve().as_uri() + "?mode=ro",),
        )
        db.execute("PRAGMA query_only=ON")
        tables = {
            r[0]
            for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }

        def count(sql):
            return db.execute(sql).fetchone()[0]

        report = {
            "visible_lots": count("SELECT COUNT(*) FROM v_lot_error_summary"),
            "with_material_in_stock": stage.coverage(db)["linked_lots"],
            "with_mms_code": None,
            "with_qa_code": None,
            "bom_products": None,
            "wip_lots": None,
            "plans": None,
            "transaction_lots": None,
            "zero_stock_keys": count(
                "SELECT COUNT(*) FROM stock.v_wms_current_balance_by_process_item WHERE quantity_decimal='0'"
            ),
        }
        for key, names in [
            ("with_mms_code", ["ops_machine"]),
            ("with_qa_code", ["ops_qa_msm", "ops_qa_msa"]),
        ]:
            if set(names) <= tables:
                codes = " UNION ".join(
                    "SELECT machine_id FROM " + name for name in names
                )
                report[key] = (
                    count(f"""SELECT COUNT(DISTINCT l.lot_id) FROM lots l JOIN v_lot_error_summary v USING(lot_pk)
                    JOIN lot_machines m USING(lot_id,route_id) WHERE m.machine_id IN ({codes})""")
                )
        if {"ops_bom", "ops_versions"} <= tables:
            report["bom_products"] = count(
                "SELECT COUNT(DISTINCT product) FROM ops_bom JOIN ops_versions USING(product,version)"
            )
        if "ops_wip" in tables:
            report["wip_lots"] = count(
                "SELECT COUNT(DISTINCT lot) FROM ops_wip w JOIN v_lot_error_summary v ON w.lot=v.lot_id AND w.product=v.product_id"
            )
        if "ops_plan" in tables:
            report["plans"] = count("SELECT COUNT(*) FROM ops_plan")
        if "ops_transactions" in tables:
            report["transaction_lots"] = count(
                "SELECT COUNT(DISTINCT lot) FROM ops_transactions t JOIN v_lot_error_summary v ON t.lot=v.lot_id"
            )
        return report


def credentials(path):
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW), "r") as f:
        st = os.fstat(f.fileno())
        if (
            not stat.S_ISREG(st.st_mode)
            or st.st_uid != os.getuid()
            or st.st_mode & 0o077
        ):
            raise PermissionError("private file required")
        config = json.load(f)
    if set(config) != {"user", "password", "dsn"} or not all(
        isinstance(v, str) and v.strip() for v in config.values()
    ):
        raise ValueError("invalid configuration")
    if config["user"].upper().strip() in {
        "SYS",
        "SYSTEM",
        "MES_DATA",
        "MES_WMS",
        "MES_MMS",
        "MES_QMS",
    }:
        raise PermissionError("dedicated reader required")
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--pilot", action="store_true")
    group.add_argument("--nightly", action="store_true")
    group.add_argument("--configure-reader", action="store_true")
    args = parser.parse_args()
    if socket.gethostname() != "mkacai-server" or (
        not args.nightly and not sys.stdin.isatty()
    ):
        parser.error("AI server only; setup requires a terminal")
    os.umask(0o077)
    root = Path.home() / "meibook-sync"
    if root.is_symlink() or root.stat().st_mode & 0o077:
        parser.error("private root required")
    path = root / "reader.json"
    if args.nightly:
        config = credentials(path)
    else:
        config = dict(
            dsn=input("Oracle host:port/service: ").strip(),
            user=input("Oracle username: ").strip(),
            password=getpass.getpass("Oracle password: "),
        )
    import oracledb

    with (
        (root / ".lock").open("a") as lock,
        tempfile.TemporaryDirectory(dir=root) as tmp,
    ):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.configure_reader:
            pending = Path(tmp) / "reader.json"
            pending.write_text(json.dumps(config))
            credentials(pending)
        with oracledb.connect(**config, tcp_connect_timeout=6, retry_count=0) as conn:
            conn.call_timeout = 15000
            cur = conn.cursor()
            cur.arraysize = 500
            rows = stage.extract(cur)
            extension = extract(cur)
            conn.rollback()
        pair = stage.build(rows, Path(tmp), "dev", extension=extension)
        report = stage.verify(pair, "dev")
        metrics = summary(pair)
        print("Dev dry-run OK:", report["ops"])
        if args.configure_reader:
            if input("DBA-approved reader for nightly staging? [y/N] ").lower() == "y":
                os.link(pending, path)  # never overwrite existing credentials
                print("Reader configured. No live changes.")
            return
        if args.pilot and input("Retain Dev staging only? [y/N] ").lower() != "y":
            return
        base = root / "export-dev"
        base.mkdir(mode=0o700, exist_ok=True)
        if (
            base.is_symlink()
            or base.stat().st_mode & 0o077
            or (base / pair.name).exists()
        ):
            raise PermissionError("unsafe destination")
        pair.rename(base / pair.name)
        print("Staged only:", pair.name)
        output = Path(tmp) / "last.json"
        output.write_text(
            json.dumps(
                {
                    "finished": datetime.now(timezone.utc).isoformat(),
                    "batch": pair.name,
                    "metrics": metrics,
                    "ops": report["ops"],
                    "overlap": report["overlap"],
                }
            )
        )
        output.replace(root / "latest-dev-report.json")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(
            "Staging failed:",
            type(exc).__name__,
            getattr(exc.args[0], "full_code", "") if exc.args else "",
            file=sys.stderr,
        )
        sys.exit(1)
