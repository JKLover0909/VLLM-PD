from unittest.mock import MagicMock, patch
import pytest
import oracledb
from domain.msm.insight import oracle_views


def test_fetch_views_mocked():
    env = {"MSM_ORACLE_DSN": "d", "MSM_ORACLE_USER": "u", "MSM_ORACLE_PASSWORD": "p"}
    with patch.dict("os.environ", env):
        with patch("oracledb.connect") as mock_conn:
            cursor = MagicMock()
            mock_conn.return_value.cursor.return_value = cursor
            cursor.description = [("INSTRUMENT_ID",), ("RISK_LEVEL",), ("ACTION_CODE",)]
            cursor.fetchall.return_value = [("huyTest5", "HIGH", "ESCALATE")]

            data = oracle_views.fetch_all_views()
            assert "calibration_action" in data
            assert mock_conn.return_value.call_timeout == 5000


def test_oracle_timeout_raises_unavailable():
    env = {"MSM_ORACLE_DSN": "d", "MSM_ORACLE_USER": "u", "MSM_ORACLE_PASSWORD": "p"}
    with patch.dict("os.environ", env):
        with patch("oracledb.connect", side_effect=oracledb.Error("Connection timeout")):
            with pytest.raises(oracle_views.OracleUnavailable):
                oracle_views.fetch_all_views()


def test_missing_credentials_raises_unavailable():
    with patch.dict("os.environ", {}, clear=True):
        with pytest.raises(oracle_views.OracleUnavailable, match="Oracle credentials missing"):
            oracle_views.get_connection()
