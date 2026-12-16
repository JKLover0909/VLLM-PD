"""Client gọi hệ thống MSM qua Kong.

Định dạng đã kiểm chứng live:
  GET  /api/dynamic/{API_ID}/get?page=&perPage=&{field}__{op}=value   (op: icontains|eq|in)
  PUT  /api/dynamic/{API_ID}/update   body = {BIND: value}   ← route ghi DUY NHẤT (POST → 404)
Lưu ý: API ghi trả "Thực thi thành công" kể cả khi 0 dòng bị ảnh hưởng → mọi thao tác ghi
phải được ĐỌC LẠI để kiểm chứng (xem actions.py).
"""
from __future__ import annotations

import time
import threading
from typing import Any

import requests

from . import config
from .trace import log


class MsmApiError(RuntimeError):
    pass


class MsmAuthError(MsmApiError):
    """JWT người dùng không hợp lệ / hết hạn → phải trả 401 cho panel, KHÔNG tự đăng nhập lại."""


class MsmClient:
    def __init__(self, username: str | None = None, password: str | None = None):
        # Chỉ dùng mật khẩu cấu hình khi dùng chính tài khoản cấu hình (CLI/eval). Không bao giờ ghép
        # mật khẩu cấu hình với một username khác (lỗ hổng B1, doc 13: token giả sub=admin → đăng nhập admin).
        if username is None and password is None:
            username, password = config.MSM_USER, config.MSM_PASSWORD
        self.username = username or ""
        self.password = password
        self.token_only = False
        self.s = requests.Session()
        self.token: str | None = None
        self._lock = threading.RLock()

    @classmethod
    def from_token(cls, token: str) -> "MsmClient":
        """Dùng chính JWT của người dùng web (identity propagation): mọi call của Agent mang danh tính
        người dùng, Kong xác thực token ở từng request. Không cần mật khẩu, không dùng tài khoản chung."""
        import base64
        payload = token.split(".")[1]
        payload += "=" * (-len(payload) % 4)
        sub = __import__("json").loads(base64.urlsafe_b64decode(payload)).get("sub", "")
        c = cls(sub, None)
        c.token_only = True                     # không có mật khẩu → không bao giờ signin() lại
        c.token = token
        c.s.headers["Authorization"] = f"Bearer {token}"
        return c

    def verify(self) -> None:
        """Kiểm token bằng chính Kong (Kong kiểm chữ ký): gọi 1 API đọc nhẹ. 401 → MsmAuthError."""
        r = self.s.get(f"{config.KONG_URL}/api/dynamic/MSM_USER_PERMISSION_CHECK_001/get",
                       params={"userName": self.username}, timeout=15)
        if r.status_code == 401:
            raise MsmAuthError(f"JWT bị Kong từ chối: {r.text[:120]}")
        if r.status_code != 200:
            raise MsmApiError(f"verify token HTTP {r.status_code}")

    # ---------------- auth
    def signin(self) -> dict:
        with self._lock:
            if self.token_only or not self.password:
                raise MsmAuthError("Phiên đăng nhập MSM hết hạn hoặc không hợp lệ — đăng nhập lại web MSM")
            if not self.username:
                raise MsmApiError("Chưa cấu hình MSM_USER/MSM_PASSWORD (agent/.env)")
            r = self.s.post(f"{config.KONG_URL}/user/signin",
                            json={"username": self.username, "password": self.password}, timeout=15)
            if r.status_code != 200:
                raise MsmApiError(f"signin {r.status_code}: {r.text[:200]}")
            data = r.json()["data"]
            self.token = data["token"]
            self.s.headers["Authorization"] = f"Bearer {self.token}"
            log("msm.signin", user=self.username)
            return data["user"]

    def _ensure(self):
        with self._lock:
            if not self.token:
                self.signin()

    # API có SQL "trực tiếp" (không có {{WHERE}}) → gửi page/perPage sẽ bị HTTP 500
    # (kiểm chứng live 04/11 với MSM_MACHINE_CALIB_JUDGE_GET_001). Frontend cũng không gửi.
    DIRECT = {"GET_USER_TABLE_COLUMN_SETTINGS", "MSA_MACHINE_GET_CURRENT_PERIODIC_001",
              "MSM_DEPARTMENT_SYS_CHECK_IS_MSM_AND_MSA_USE_001", "MSM_GET_EXCEL_CONFIG_001",
              "MSM_MACHINE_CALIB_JUDGE_GET_001", "MSM_MACHINE_CALIB_JUDGE_GET_002",
              "MSM_MACHINE_CALIB_JUDGE_GET_003", "MSM_MACHINE_CALIB_JUDGE_GET_004",
              "MSM_MACHINE_DASHBOARD_GET_001", "MSM_MACHINE_DEPARTMENT_GET", "MSM_MACHINE_GET_ALL_MACHINE_ID_001",
              "MSM_MACHINE_GET_LATEST_BY_MODEL_001", "MSM_PLAN_FILE_MONTH_GET_001", "MSM_PROCESS_PHYSICAL_GET",
              "MSM_TRACE_DIAGRAM_GET_001", "MSM_USER_CHECK_001", "MSM_USER_CHECK_MKHC_001",
              "MSM_USER_PERMISSION_CHECK_001", "SLM_DEPARTMENT_GET_001", "SLM_USER_GET_001"}

    # ---------------- read
    def get(self, api_id: str, params: dict | None = None) -> dict:
        self._ensure()
        tok = self.token
        p = dict(params or {}) if api_id in self.DIRECT else {"page": 1, "perPage": 999, **(params or {})}
        t0 = time.perf_counter()
        r = self.s.get(f"{config.KONG_URL}/api/dynamic/{api_id}/get", params=p, timeout=20)
        if r.status_code == 401:                       # token hết hạn → đăng nhập lại 1 lần
            with self._lock:
                if self.token == tok:
                    self.signin()
            r = self.s.get(f"{config.KONG_URL}/api/dynamic/{api_id}/get", params=p, timeout=20)
        ms = round((time.perf_counter() - t0) * 1000)
        if r.status_code != 200:
            log("msm.get.error", api=api_id, http=r.status_code, body=r.text[:160])
            raise MsmApiError(f"{api_id} HTTP {r.status_code}: {r.text[:160]}")
        body = r.json()
        rows = body.get("data") or []
        if isinstance(rows, dict):
            rows = [rows]
        log("msm.get", api=api_id, params={k: v for k, v in p.items() if k not in ("page", "perPage")},
            rows=len(rows), ms=ms)
        return {"rows": rows, "pagination": body.get("pagination"), "requestId": body.get("requestId")}

    def rows(self, api_id: str, params: dict | None = None) -> list[dict]:
        return self.get(api_id, params)["rows"]

    # ---------------- file
    def upload(self, filename: str, content: bytes, content_type: str = "application/octet-stream") -> str:
        """Giống FE (msm-machine-calibration.js:725-748): POST /api/file-common/upload, field 'files',
        1 file/request → data[0].fileURL (vd /api/file-common/download/<uuid>)."""
        self._ensure()
        r = self.s.post(f"{config.KONG_URL}/api/file-common/upload",
                        files={"files": (filename, content, content_type)}, timeout=60)
        if r.status_code != 200:
            raise MsmApiError(f"upload HTTP {r.status_code}: {r.text[:200]}")
        url = ((r.json().get("data") or [{}])[0] or {}).get("fileURL")
        if not url:
            raise MsmApiError(f"upload: không có fileURL trong phản hồi {r.text[:200]}")
        log("msm.upload", file=filename, bytes=len(content), url=url)
        return url

    # ---------------- write
    # Giống hệt frontend (services/msm-machine-service.js): POST /insert, PUT /update,
    # DELETE /delete (có JSON body); body dùng key camelCase.
    VERBS = {"insert": "POST", "update": "PUT", "delete": "DELETE"}

    def write(self, api_id: str, payload: dict[str, Any], verb: str = "update") -> dict:
        self._ensure()
        t0 = time.perf_counter()
        r = self.s.request(self.VERBS[verb], f"{config.KONG_URL}/api/dynamic/{api_id}/{verb}",
                           json=payload, timeout=25)
        ms = round((time.perf_counter() - t0) * 1000)
        ok = r.status_code == 200
        body = r.json() if r.headers.get("content-type", "").startswith("application/json") else {"raw": r.text}
        log("msm.write", api=api_id, verb=verb, http=r.status_code, ms=ms, payload=payload,
            requestId=body.get("requestId"), message=body.get("message"))
        if r.status_code == 401:
            raise MsmAuthError("Phiên đăng nhập MSM hết hạn hoặc không hợp lệ")
        if not ok:
            raise MsmApiError(f"{api_id} HTTP {r.status_code}: {r.text[:200]}")
        return body
