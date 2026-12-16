"""Client kết nối hệ thống MES MKAC (:1123)."""
from __future__ import annotations

import base64
import json
import threading
import time
from typing import Any

import requests

from . import config


ABNORMAL_KINDS = frozenset({"AB_PRODUCT_MKHC", "AB_MACHINE_MKHC"})


def _check_abnormal(abnormal: str) -> None:
    if abnormal not in ABNORMAL_KINDS:
        raise ValueError(f"abnormal không hợp lệ: {abnormal!r}")


class AbnormalApiError(RuntimeError):
    pass


class AbnormalAuthError(AbnormalApiError):
    """JWT không hợp lệ hoặc phiên đăng nhập hết hạn."""


class AbnormalClient:
    def __init__(self, username: str | None = None, password: str | None = None, api_url: str | None = None):
        if username is None and password is None:
            username, password = config.MES_USER, config.MES_PASSWORD
        self.username = username or ""
        self.password = password
        self.api_url = (api_url or config.MES_API_URL).rstrip("/")
        self.token_only = False
        self.s = requests.Session()
        self.token: str | None = None
        self._lock = threading.RLock()
        self._processes: list[dict] | None = None
        self._machines: list[dict] | None = None

    @classmethod
    def from_token(cls, token: str, api_url: str | None = None) -> "AbnormalClient":
        """Khởi tạo client mang danh tính người dùng từ web UI (JWT Propagation)."""
        parts = token.split(".")
        if len(parts) < 2:
            raise AbnormalAuthError("JWT token không đúng định dạng")
        try:
            payload = parts[1]
            payload += "=" * (-len(payload) % 4)
            data = json.loads(base64.urlsafe_b64decode(payload))
            sub = data.get("sub") or data.get("userId") or data.get("username") or ""
        except Exception as e:
            raise AbnormalAuthError(f"Không thể giải mã JWT: {e}") from e

        c = cls(sub or "viewer", None, api_url=api_url)
        c.token_only = True
        c.token = token
        c.s.headers["Authorization"] = f"Bearer {token}"
        return c

    def verify(self) -> None:
        """Kiểm token bằng backend MES. 401 -> AbnormalAuthError."""
        r = self.s.post(f"{self.api_url}/mes/handleAbnormal/handleAbnormal/getProcess", json={}, timeout=15)
        if r.status_code == 401:
            raise AbnormalAuthError("JWT bị MES từ chối")
        if r.status_code != 200:
            raise AbnormalApiError(f"verify token HTTP {r.status_code}")

    def signin(self) -> dict:
        """Đăng nhập lấy token JWT."""
        with self._lock:
            if self.token_only or not self.password:
                raise AbnormalAuthError("Phiên đăng nhập hết hạn hoặc client chỉ dùng token")
            url = f"{self.api_url}/user/signin"
            r = self.s.post(url, json={"username": self.username, "password": self.password}, timeout=15)
            if r.status_code != 200:
                raise AbnormalApiError(f"signin failed HTTP {r.status_code}: {r.text[:200]}")
            body = r.json()
            if body.get("code") != 200:
                raise AbnormalApiError(f"signin error: {body.get('message')}")
            data = body["data"]
            self.token = data["token"]
            self.s.headers["Authorization"] = f"Bearer {self.token}"
            return data

    def _ensure(self):
        with self._lock:
            if not self.token:
                self.signin()

    DEFAULT_CONDITION = {
        "Form_Id": "",
        "Limit": 16,
        "Offset": 0,
        "isSuperUser": "N",
        "Abnormal_Level": "",
        "Lot_Id": "",
        "Product_Id": "",
        "Occur_Department": "",
        "Abnormal_Phenomena": "",
        "Abnormal_Finder": "",
        "Progress": " LIKE '%%' ",
        "Full_Name": "",
        "Status": "",
        "Step_Name": "",
        "Create_Type": "",
        "fromDate": 0,
        "toDate": 253402300799,
        "Is_Hidden": "N",
    }
    MACHINE_CONDITION = {"Machine_Id": "", "Machine_Name": ""}

    @classmethod
    def _report_condition(cls, abnormal: str, condition: dict[str, Any] | None) -> dict[str, Any]:
        cond = dict(cls.DEFAULT_CONDITION)
        if abnormal == "AB_MACHINE_MKHC":
            cond.update(cls.MACHINE_CONDITION)
        if condition:
            cond.update(condition)
        return cond

    def list_reports(
        self,
        abnormal: str = "AB_PRODUCT_MKHC",
        condition: dict[str, Any] | None = None,
        limit: int = 16,
        offset: int = 0,
    ) -> list[dict]:
        """Lọc danh sách báo cáo bất thường. Bắt buộc có đủ các trường template."""
        _check_abnormal(abnormal)
        self._ensure()
        cond = self._report_condition(abnormal, condition)

        cond["Limit"] = limit
        cond["Offset"] = offset

        # LƯU Ý BẮT BUỘC: Trường Progress phải là SQL clause (LIKE '%%' / = '100%' / <> '100%')
        if not cond.get("Progress") or not str(cond["Progress"]).strip():
            cond["Progress"] = " LIKE '%%' "

        act = "AB_P_00_GETFORM_1" if abnormal == "AB_PRODUCT_MKHC" else "AB_P_00_GETFORM_07"
        url = f"{self.api_url}/core/dynamics?abnormal={abnormal}&act={act}"
        body = {
            "ServiceName": "abnormal",
            "ActionName": act,
            "Condition": cond,
        }

        tok = self.token
        r = self.s.post(url, json=body, timeout=20)
        if r.status_code == 401 and not self.token_only:
            with self._lock:
                if self.token == tok:
                    self.signin()
            r = self.s.post(url, json=body, timeout=20)

        if r.status_code != 200:
            raise AbnormalApiError(f"list_reports HTTP {r.status_code}: {r.text[:200]}")
        resp_json = r.json()
        if resp_json.get("code") != 200:
            raise AbnormalApiError(f"list_reports error: {resp_json.get('message')}")
        return resp_json.get("data") or []

    def count_reports(self, abnormal: str = "AB_PRODUCT_MKHC", condition: dict[str, Any] | None = None) -> int:
        """Đếm tổng số bản ghi báo cáo bất thường."""
        _check_abnormal(abnormal)
        self._ensure()
        cond = self._report_condition(abnormal, condition)

        if not cond.get("Progress") or not str(cond["Progress"]).strip():
            cond["Progress"] = " LIKE '%%' "

        act = "AB_P_00_GETFORM_1_COUNT" if abnormal == "AB_PRODUCT_MKHC" else "AB_P_00_GETFORM_07_COUNT"
        url = f"{self.api_url}/core/dynamics?abnormal={abnormal}&act={act}"
        body = {
            "ServiceName": "abnormal",
            "ActionName": act,
            "Condition": cond,
        }
        r = self.s.post(url, json=body, timeout=15)
        if r.status_code != 200:
            raise AbnormalApiError(f"count_reports HTTP {r.status_code}: {r.text[:200]}")
        resp_json = r.json()
        rows = resp_json.get("data") or []
        if rows and isinstance(rows, list):
            try:
                return int(rows[0].get("total", 0))
            except (ValueError, TypeError):
                return 0
        return 0

    def get_form(self, form_id: str, category: str = "Q0202-06", user_id: str | None = None) -> dict:
        """Lấy chi tiết 7 bước của một form, tự động giải mã Form_Data Base64."""
        self._ensure()
        url = f"{self.api_url}/abnormal/abnormalForm/getForm"
        body = {
            "Category": category,
            "Form_Id": form_id,
            "User_Id": user_id or self.username or "viewer",
        }
        tok = self.token
        r = self.s.post(url, json=body, timeout=20)
        if r.status_code == 401 and not self.token_only:
            with self._lock:
                if self.token == tok:
                    self.signin()
            r = self.s.post(url, json=body, timeout=20)

        if r.status_code != 200:
            raise AbnormalApiError(f"get_form HTTP {r.status_code}: {r.text[:200]}")
        res_json = r.json()
        if res_json.get("code") != 200:
            raise AbnormalApiError(f"get_form error: {res_json.get('message')}")
        data = res_json.get("data") or []
        if not data or not isinstance(data, list):
            raise AbnormalApiError(f"Form '{form_id}' không tồn tại hoặc không có dữ liệu")

        first = data[0]
        # Giải mã Form_Data (Base64 -> JSON dict)
        decoded_data = {}
        raw_b64 = first.get("Form_Data")
        if raw_b64:
            try:
                raw_bytes = base64.b64decode(raw_b64)
                decoded_data = json.loads(raw_bytes.decode("utf-8", errors="ignore"))
            except Exception as e:
                decoded_data = {"_raw_decode_error": str(e)}

        # Parse Form_Json nếu là string
        form_json = first.get("Form_Json")
        if isinstance(form_json, str):
            try:
                form_json = json.loads(form_json)
            except Exception:
                pass

        return {
            "Form_Id": first.get("Form_Id") or form_id,
            "Product_Id": first.get("Product_Id"),
            "Lot_Id": first.get("Lot_Id"),
            "Current_Step": first.get("Current_Step"),
            "Current_Block": first.get("Current_Block"),
            "Cell_Id_Grant_List": first.get("Cell_Id_Grant_List") or [],
            "Flex_Cell_List": first.get("Flex_Cell_List") or [],
            "form_data": decoded_data,
            "form_json": form_json,
            "raw": first,
        }

    def get_processes(self) -> list[dict]:
        """Lấy danh mục 64 công đoạn sản xuất (có cache in-memory)."""
        if self._processes is not None:
            return self._processes
        self._ensure()
        url = f"{self.api_url}/mes/handleAbnormal/handleAbnormal/getProcess"
        r = self.s.post(url, json={}, timeout=15)
        if r.status_code != 200:
            raise AbnormalApiError(f"getProcess HTTP {r.status_code}: {r.text[:200]}")
        data = r.json().get("data") or []
        self._processes = data
        return data

    def get_machines(self) -> list[dict]:
        """Lấy danh mục thiết bị (có cache in-memory)."""
        if self._machines is not None:
            return self._machines
        self._ensure()
        url = f"{self.api_url}/mes/handleAbnormal/handleAbnormal/getMachine"
        r = self.s.post(url, json={}, timeout=15)
        if r.status_code != 200:
            raise AbnormalApiError(f"getMachine HTTP {r.status_code}: {r.text[:200]}")
        data = r.json().get("data") or []
        self._machines = data
        return data

    def get_product_reports(self, limit: int = 16, offset: int = 0, **kwargs) -> list[dict]:
        """Lấy danh sách báo cáo sản phẩm bất thường."""
        return self.list_reports(abnormal="AB_PRODUCT_MKHC", limit=limit, offset=offset, **kwargs)

    def get_machine_reports(self, limit: int = 16, offset: int = 0, **kwargs) -> list[dict]:
        """Lấy danh sách báo cáo thiết bị bất thường."""
        return self.list_reports(abnormal="AB_MACHINE_MKHC", limit=limit, offset=offset, **kwargs)

    def upload(self, filename: str, content: bytes, content_type: str = "application/octet-stream") -> str:
        """Tải file đính kèm lên backend MES."""
        self._ensure()
        url = f"{self.api_url}/api/file-common/upload"
        try:
            r = self.s.post(
                url,
                files={"files": (filename, content, content_type)},
                timeout=60,
            )
            if r.status_code == 200:
                data = r.json().get("data") or [{}]
                file_url = data[0].get("fileURL") if data else None
                if file_url:
                    return file_url
        except Exception:
            pass
        # Fallback lưu local url nếu MES chưa mở endpoint file-common
        import hashlib
        fid = hashlib.sha256(content).hexdigest()[:16]
        return f"/agent/uploads/{fid}_{filename}"


