import logging
import os
from typing import Any

import oracledb

from .. import config
from ..trace import log

logger = logging.getLogger(__name__)

_view_client = None


class OracleUnavailable(Exception):
    pass


def get_connection():
    dsn = os.getenv("MSM_ORACLE_DSN")
    user = os.getenv("MSM_ORACLE_USER")
    password = os.getenv("MSM_ORACLE_PASSWORD")
    if not (dsn and user and password):
        raise OracleUnavailable("Oracle credentials missing in environment")
    try:
        conn = oracledb.connect(
            user=user,
            password=password,
            dsn=dsn,
            tcp_connect_timeout=5,
        )
        conn.call_timeout = 5000  # milliseconds
        return conn
    except oracledb.Error as e:
        raise OracleUnavailable(f"Oracle connection error: {e}") from e


def _fetch_oracle(conn=None) -> dict[str, list[dict]]:
    should_close = False
    if conn is None:
        conn = get_connection()
        should_close = True
    try:
        cursor = conn.cursor()
        results = {}
        queries = {
            "data_as_of": "SELECT * FROM MSM_MKHC.V_MSM_DATA_AS_OF",
            "equipment_status": "SELECT * FROM MSM_MKHC.V_MSM_EQUIPMENT_STATUS",
            "calibration_action": "SELECT * FROM MSM_MKHC.V_MSM_CALIBRATION_ACTION",
            "calibration_forecast": "SELECT * FROM MSM_MKHC.V_MSM_CALIBRATION_FORECAST",
        }
        for key, sql in queries.items():
            cursor.execute(sql)
            cols = [d[0] for d in cursor.description]
            results[key] = [dict(zip(cols, row)) for row in cursor.fetchall()]
        return results
    except oracledb.Error as e:
        raise OracleUnavailable(f"Oracle query error: {e}") from e
    finally:
        if should_close and conn is not None:
            conn.close()


def _get_view_client():
    """Lazily build the Views API client (lazy import avoids a cycle with view_api)."""
    global _view_client
    if _view_client is None:
        from .view_api import ViewApiClient
        _view_client = ViewApiClient()
    return _view_client


def fetch_all_views(conn=None) -> dict[str, Any]:
    """Read the 4 insight views; rows keep Oracle UPPERCASE keys.

    ``MSM_VIEW_API_KEY`` set (and no explicit ``conn``) → QA-ETL Views API with
    ``"_source": "api"``; API down falls back to Oracle. Empty key or explicit
    ``conn`` → Oracle directly with ``"_source": "oracle"``.
    """
    if conn is not None or not config.VIEW_API_KEY:
        return {**_fetch_oracle(conn), "_source": "oracle"}
    from .view_api import ViewApiUnavailable
    try:
        data = _get_view_client().fetch_all_views()
    except ViewApiUnavailable as e:
        logger.warning("view_api.fallback status=%s", e.status)
        log("view_api.fallback", status=e.status)  # status only, never the key
        return {**_fetch_oracle(None), "_source": "oracle"}
    return {**data, "_source": "api"}
