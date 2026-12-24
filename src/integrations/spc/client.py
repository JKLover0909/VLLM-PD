"""Client for the SPC read APIs (shapes in ``Markdowns/SPC_API.md``).

Every failure becomes ``SpcError`` with a fixed message: the server can report
errors with HTTP 200, and neither its body nor the URL may reach the caller.
Redirects are not followed.
"""
from __future__ import annotations

from typing import Any

import requests


class SpcError(RuntimeError):
    pass


def _bad_shape() -> SpcError:
    return SpcError("SPC response has an unexpected shape")


def _rows(value: Any) -> list[dict]:
    if not isinstance(value, list) or not all(isinstance(row, dict) for row in value):
        raise _bad_shape()
    return value


class SpcClient:
    def __init__(self, api_url: str, session: requests.Session | None = None,
                 timeout: float = 20.0):
        self.api_url = api_url.rstrip("/")
        self.session = session if session is not None else requests.Session()
        self.timeout = timeout

    def link_checksheets(self) -> list[dict]:
        return _rows(self._data("SPC_LinkChecksheet/GetAllLinkChecksheet"))

    def main(self, line: str, month: str) -> dict:
        body = self._get("SPC_Main",
                         {"Category_ID": line, "Month": month, "FolowType": "Month"})
        if not isinstance(body, dict) or not isinstance(body.get("Data_Master"), dict):
            raise _bad_shape()
        return body

    def data(self, line: str, month: str) -> list[dict]:
        body = self._get("SPC_Data",
                         {"Category_ID": line, "Month": month, "TypeSearch": "Month"})
        if not isinstance(body, list) or not all(isinstance(g, list) for g in body):
            raise _bad_shape()
        return _rows([row for group in body for row in group])

    def x_chart(self, line: str) -> dict:
        body = self._get("SPC_X_Chart", {"Category_ID": line})
        if not isinstance(body, dict) or not isinstance(body.get("Data"), list):
            raise _bad_shape()
        return body

    def apns(self, line: str) -> list[dict]:
        return _rows(self._data("SPC_Data/GetListAPNByCategory", {"Category_ID": line}))

    def machines(self, line: str) -> list[dict]:
        return _rows(self._data("SPC_Data/GetListMachineByCategory", {"Category_ID": line}))

    def lots(self, line: str) -> list[dict]:
        return _rows(self._data("SPC_Data/GetListLotByCategory", {"Category_ID": line}))

    def machine_lock(self, machine_id: str) -> object:
        status = self._data("SPC_Error/CheckMachineLockStatus", {"machineId": machine_id})
        if not isinstance(status, list):
            raise _bad_shape()
        return status

    def _data(self, endpoint: str, params: dict | None = None) -> Any:
        """``data`` of a ``{"code", "message", "data"}`` envelope."""
        body = self._get(endpoint, params)
        if not isinstance(body, dict) or body.get("code") != 200 or "data" not in body:
            raise _bad_shape()
        return body["data"]

    def _get(self, endpoint: str, params: dict | None = None) -> Any:
        try:
            response = self.session.get(
                f"{self.api_url}/api/v1/spc/{endpoint}", params=params,
                timeout=self.timeout, allow_redirects=False)
        except requests.RequestException:
            raise SpcError("SPC request failed") from None
        if response.status_code != 200:
            raise SpcError(f"SPC returned HTTP {response.status_code}")
        try:
            body = response.json()
        except ValueError:
            raise SpcError("SPC response is not JSON") from None
        # Objects without an envelope (SPC_Main, SPC_X_Chart) still use it for errors.
        if isinstance(body, dict) and "code" in body and body["code"] != 200:
            raise SpcError("SPC reported an error")
        return body
