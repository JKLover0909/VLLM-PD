"""Test insight/export.py (002 luồng A): CSV UTF-8 BOM, đủ dòng, hết hạn sau 1 giờ."""
import csv
import os
import time

import pytest

from domain.msm import config
from domain.msm.insight import export


@pytest.fixture(autouse=True)
def _data_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)


def test_save_csv_roundtrip_utf8_bom():
    eid = export.save_csv(["Mã máy", "Tên"], [["M1", "Tên có dấu, có phẩy"], ["M2", "X"]])
    assert eid
    p = export.path_for(eid)
    assert p is not None and p.exists()
    raw = p.read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf")          # UTF-8 BOM — mở được bằng Excel
    with p.open(encoding="utf-8-sig", newline="") as f:
        data = list(csv.reader(f))
    assert data == [["Mã máy", "Tên"], ["M1", "Tên có dấu, có phẩy"], ["M2", "X"]]


def test_save_csv_all_rows():
    """CSV = mọi dòng (không cắt 15)."""
    rows = [[f"M{i}", "tên"] for i in range(40)]
    eid = export.save_csv(["Mã máy", "Tên"], rows)
    with export.path_for(eid).open(encoding="utf-8-sig", newline="") as f:
        data = list(csv.reader(f))
    assert len(data) == 41                          # header + 40 dòng
    assert data[40] == ["M39", "tên"]


def test_export_id_filename_safe():
    eid = export.save_csv(["A"], [["1"]])
    assert "/" not in eid and ".." not in eid and eid == eid.lower()


def test_path_for_unknown_returns_none():
    assert export.path_for("khong-ton-tai") is None
    assert export.path_for("") is None
    assert export.path_for("../../etc/passwd") is None


def test_path_for_expired_after_1h():
    eid = export.save_csv(["A"], [["1"]])
    p = export.path_for(eid)
    old = time.time() - 3601
    os.utime(p, (old, old))
    assert export.path_for(eid) is None
    assert not p.exists()                           # đã dọn file hết hạn
