"""Shared fakes and fixtures for the fivem1e tests (no network)."""
from __future__ import annotations

import json
import json as _json
import threading
from typing import Any


def make_steps(waiting: str | None = None, skipped: tuple[str, ...] = ()) -> list[dict]:
    """Build 30 steps: done, one waiting step, explicit skipped steps, the rest not reached."""
    steps = []
    for i in range(1, 31):
        step_id = f"{i:02d}"
        if waiting is not None and step_id == waiting:
            status = "1"
        elif step_id in skipped:
            status = "3"
        elif waiting is not None and i < int(waiting):
            status = "2"
        elif waiting is None:
            status = "2"
        else:
            status = "0"
        steps.append({"Step_Id": step_id, "Status": status})
    return steps


def make_report(
    report_id: str,
    manage_code: str,
    changes: str,
    *,
    rank: str = "A",
    drbfm: str = "Không/いいえ",
    customer: str = "1",
    waiting: str | None = "16",
    skipped: tuple[str, ...] = (),
    description: str = "",
    reason: str = "",
    department: str = "C04",
    change_type: str = "2",
) -> dict[str, Any]:
    return {
        "Report_Id": report_id,
        "Changes": changes,
        "Reason": reason,
        "Department": department,
        "Description": description,
        "Change_Type": change_type,
        "Maker": "0",
        "Report_Rank": rank,
        "Is_Drbfm": drbfm,
        "Is_Regischanging_Customer": customer,
        "Manage_Code": manage_code,
        "Applicable_Product_Code": "ALL",
        "Release_Date": "2026-01-06T08:29",
        "Handle_Status": "1",
        "Pic_Email_Ext": "Nguyễn Thị Cúc, ID: V000084",
        "Meeting_5m1e": "2025-12-16T15:00",
        "Tms": "PE3-001",
        "First_30_Lots": "Y",
        "Meeting_Final_Result": "",
        "Approve_Changes": "",
        "Approve_Changes_2": None,
        "Standard_Code": "",
        "Release_Status": "",
        "Date_Send": "",
        "Date_Approve": "",
        "Initial_Result": "",
        "Date_Removal": "",
        "Note": "",
        "Process": make_steps(waiting, skipped),
    }


REPORTS = [
    make_report(
        "PCB_5M1E_20251216_0119",
        "HB-C04-2512-01",
        "Đánh giá khởi động máy Hot press",
        rank="A",
        drbfm="Không/いいえ",
        customer="1",
        waiting="16",
        description="Máy mới cho nhà máy mới",
        reason="Máy mới",
        department="C04",
        change_type="2",
    ),
    make_report(
        "PCB_5M1E_20260106_0200",
        "HB-A01-2601-02",
        "Thay đổi vật liệu nhựa",
        rank="B",
        drbfm="Có/はい",
        customer="0",
        waiting="12",
        skipped=("11",),
        description="Đổi nhà cung cấp",
        reason="Vật liệu mới",
        department="A01",
        change_type="4",
    ),
    make_report(
        "PCB_5M1E_20260106_0300",
        "HB-B02-2601-03",
        "Tăng tốc độ dây chuyền",
        rank="A",
        drbfm="Có/はい",
        customer="1",
        waiting=None,
        description="Tối ưu năng suất",
        reason="Cải tiến",
        department="B02",
        change_type="2",
    ),
    make_report(
        "PCB_5M1E_20260107_0400",
        "HB-J01-2601-04",
        "Đổi quy trình làm sạch",
        rank="B",
        drbfm="Không/いいえ",
        customer="0",
        waiting="20",
        description="Quy trình mới",
        reason="Cải tiến",
        department="J01",
        change_type="4",
    ),
]


class FakeResponse:
    def __init__(self, status_code: int = 200, payload: dict | None = None):
        self.status_code = status_code
        self._payload = payload or {}

    def json(self) -> dict:
        return self._payload


class FakeSession:
    """Minimal requests.Session replacement that slices fake rows by Offset/Limit."""

    def __init__(
        self,
        rows: list[dict] | None = None,
        *,
        token: str = "tok-test",
        unauthorized_once: bool = False,
        always_unauthorized: bool = False,
        api_status: int | None = None,
        user: dict | None = None,
    ):
        self.rows = list(rows if rows is not None else REPORTS)
        self.token = token
        self.unauthorized_once = unauthorized_once
        self.always_unauthorized = always_unauthorized
        self.api_status = api_status
        self.user = user
        self.headers: dict[str, str] = {}
        self.signin_calls = 0
        self.data_calls = 0
        self.data_bodies: list[dict] = []

    def post(self, url: str, json: dict | None = None, timeout: int | None = None) -> FakeResponse:
        if url.endswith("/user/signin"):
            self.signin_calls += 1
            data: dict = {"token": self.token}
            if self.user is not None:
                data["user"] = self.user
            return FakeResponse(200, {"code": 200, "data": data})

        self.data_calls += 1
        body = dict(json or {})
        self.data_bodies.append(body)
        if self.always_unauthorized or self.unauthorized_once:
            self.unauthorized_once = False
            return FakeResponse(401, {"code": 401, "message": "expired"})
        if self.api_status is not None:
            return FakeResponse(self.api_status, {"code": self.api_status, "message": "boom"})

        offset = int(body.get("Offset", 0))
        limit = int(body.get("Limit", 240))
        return FakeResponse(200, {"code": 200, "data": self.rows[offset: offset + limit]})


class FakeClient:
    def __init__(self, rows: list[dict] | None = None, truncated: bool = False, token: str = "tok-test"):
        self.rows = list(rows if rows is not None else REPORTS)
        self.truncated = truncated
        self.token = token
        self.username = "tester"
        self.loads = 0

    def load_reports(self, force: bool = False) -> tuple[list[dict], bool]:
        self.loads += 1
        return self.rows, self.truncated


class FakeSelectSession:
    """GET-only session serving one manageSelectByElement payload (C10 contract test)."""

    def __init__(self, payload: dict):
        self.payload = payload
        self.headers: dict = {}
        self.get_calls = 0
        self.url = ""

    def get(self, url: str, timeout: int | None = None) -> FakeResponse:
        self.get_calls += 1
        self.url = url
        return FakeResponse(200, self.payload)


class FakeCatalogSession:
    """GET-only session for the 5M1E catalog API; serves one payload per view."""

    def __init__(self, payloads: dict[str, dict] | None = None, status: int | None = None):
        self.payloads = payloads or {}
        self.status = status
        self.headers: dict[str, str] = {}
        self.calls: list[tuple[str, dict]] = []

    def get(self, url: str, params: dict | None = None, timeout: int | None = None,
            headers: dict | None = None) -> FakeResponse:
        view = url.rsplit("/", 1)[-1]
        self.calls.append((view, dict(params or {})))
        if self.status is not None:
            return FakeResponse(self.status, {"detail": "Database unavailable"})
        if view not in self.payloads:
            raise AssertionError(f"FakeCatalogSession: unexpected catalog view {view!r}")
        return FakeResponse(200, self.payloads[view])


SEARCH_OPTION_VALUE = [
    {"Field": "Manage_Code", "Title": "Mã quản lý", "Type": "text"},
    {"Field": "Changes", "Title": "Nội dung thay đổi", "Type": "text"},
    {"Field": "Reason", "Title": "Lý do", "Type": "text"},
    {"Field": "Department", "Title": "Công đoạn", "Type": "select"},
    {"Field": "Change_Type", "Title": "Loại thay đổi", "Type": "text"},
    {"Field": "Applicable_Product_Code", "Title": "Mã sản phẩm áp dụng", "Type": "text"},
    {"Field": "Maker", "Title": "Người lập", "Type": "text"},
    {"Field": "Report_Rank", "Title": "Hạng", "Type": "text"},
    {"Field": "Lot_Id", "Title": "Lot", "Type": "text"},
]

FORM_FIELDS = [
    {"Field_Name": "Report_Rank", "Label_VN": "Hạng báo cáo", "Control_Type": "text", "Options": []},
    {"Field_Name": "Department", "Label_VN": "Công đoạn", "Control_Type": "select",
     "Options": [{"value": "C04", "label": "Ép / Pressing"}]},
    {"Field_Name": "Approve_Changes", "Label_VN": "Kết quả họp", "Control_Type": "select",
     "Options": ["Đạt", "Không đạt"]},
]

I18N_ROWS = [
    {"Key": "5m1e.rank", "Vi": "Hạng", "En": "Rank", "Ja": "ランク", "Ch": "等级"},
    {"Key": "5m1e.department", "Vi": "Công đoạn", "En": "Department", "Ja": "工程", "Ch": "工序"},
]


class FakeReadSession:
    """POST-only session serving the web read endpoints (C11/C13: dynamics, htmlForm, i18n)."""

    def __init__(self, profile_rows: list[dict] | None = None):
        self.headers: dict[str, str] = {}
        self.posts: list[tuple[str, dict]] = []
        self.gets: list[str] = []
        self.profile_rows = profile_rows

    def get(self, url: str, timeout: int | None = None) -> FakeResponse:
        self.gets.append(url)
        if url.endswith("/languagelogin"):
            return FakeResponse(200, {"code": 200, "data": I18N_ROWS})
        return FakeResponse(400, {"code": 400, "message": "route không nằm trong thiết kế"})

    def post(self, url: str, json: dict | None = None, timeout: int | None = None) -> FakeResponse:
        self.posts.append((url, dict(json or {})))
        if url.endswith("/user/signin"):
            return FakeResponse(200, {"code": 200, "data": {"token": self.headers.get("tok", "t")}})
        if url.endswith("/api/dynamics"):
            action = (json or {}).get("ActionName")
            if action == "SEARCH_BAR_FIND_OPTION":
                return FakeResponse(200, {
                    "code": 200,
                    "data": [{"Option_Value": _json.dumps(SEARCH_OPTION_VALUE, ensure_ascii=False)}],
                })
            if action == "COR_CP_00_EDIT":
                return FakeResponse(200, {"code": 200, "data": self.profile_rows or []})
            return FakeResponse(200, {"code": 200, "data": []})
        if "htmlForm" in url:
            return FakeResponse(200, {"code": 200, "data": FORM_FIELDS})
        if url.endswith("/languagelogin"):
            return FakeResponse(200, {"code": 200, "data": I18N_ROWS})
        return FakeResponse(400, {"code": 400, "message": "route không nằm trong thiết kế"})


class ScriptedLLM:
    """Returns prepared chat responses in order, then repeats the last one."""

    def __init__(self, responses: list[dict]):
        self.responses = responses
        self.calls: list[dict] = []

    def chat(self, messages, tools=None, tool_choice=None, **kwargs):
        self.calls.append({"messages": messages, "tools": tools, **kwargs})
        if len(self.responses) > 1:
            return self.responses.pop(0)
        return self.responses[0]


def tool_call(name: str, args: dict) -> dict:
    return {
        "id": f"call_{name}",
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
    }


class BlockingLLM(ScriptedLLM):
    """ScriptedLLM that blocks one chosen call until the test releases it."""

    def __init__(self, responses: list[dict], started: threading.Event,
                 release: threading.Event, block_on_call: int = 0):
        super().__init__(responses)
        self.started = started
        self.release = release
        self.block_on_call = block_on_call

    def chat(self, messages, tools=None, tool_choice=None, **kwargs):
        if len(self.calls) == self.block_on_call:
            self.started.set()
            if not self.release.wait(timeout=5):
                raise AssertionError("BlockingLLM: release was not set")
        return super().chat(messages, tools=tools, tool_choice=tool_choice, **kwargs)
