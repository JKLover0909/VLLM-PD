"""get_daily_digest: từ tự chỉ ("tôi", "mình"…) ở tham số pic phải thành tài khoản hiện tại (pic=None).

Ca lỗi thật: model gọi get_daily_digest {"pic": "tôi"} (D1 eval), build_digest lọc theo mã "tôi"
→ không khớp PIC nào → bản tin rỗng.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # agent/
sys.path.insert(0, str(Path(__file__).resolve().parent))       # tests/msm → fakes

from fakes import FakeClient  # noqa: E402
from domain.msm import rules as domain  # noqa: E402
from domain.msm.insight import digest  # noqa: E402
from domain.msm.tools import Toolbox  # noqa: E402

TODAY = domain.parse_date("2026-10-01")

def _tables():
    return {
        "MSM_MACHINE_GET_001": [
            {"machineId": "M1", "machineName": "Máy 1", "status": "Active",
             "calibrationStatus": "Start calibration", "nextCalibration": TODAY,
             "pic": "018137", "departmentId": "D1"},
        ],
        "SLM_USER_GET_001": [{"userName": "018137", "fullName": "Nguyễn Văn A"}],
    }

@pytest.fixture
def seen(monkeypatch):
    """Ghi lại tham số pic mà tool truyền cho digest.build_digest (rồi chạy bản thật)."""
    calls = []
    orig = digest.build_digest

    def _spy(client, pic=None, today=None):
        calls.append(pic)
        return orig(client, pic, today)

    monkeypatch.setattr(digest, "build_digest", _spy)
    return calls

def _tb(username="admin"):
    return Toolbox(FakeClient(_tables(), username=username), kb=object())

@pytest.mark.parametrize("raw", ["tôi", "Tôi", "mình", "của tôi", "me", "  tôi  "])
def test_self_reference_pic_becomes_current_account(seen, raw):
    _tb().call("get_daily_digest", {"pic": raw})
    assert seen == [None]

def test_real_pic_code_passes_through(seen):
    _tb().call("get_daily_digest", {"pic": "018137"})
    assert seen == ["018137"]

def test_missing_pic_stays_none_and_empty_stays_empty(seen):
    tb = _tb()
    tb.call("get_daily_digest", {})
    tb.call("get_daily_digest", {"pic": ""})
    assert seen == [None, ""]
