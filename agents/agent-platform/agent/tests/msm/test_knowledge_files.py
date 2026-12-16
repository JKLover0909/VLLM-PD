"""SC2: every knowledge file is well-formed (design §7 SC2)."""
from pathlib import Path

import pytest

from domain.msm import frontmatter, kb
from domain.msm.tools import REGISTRY

ROOT = Path(__file__).resolve().parents[3] / "knowledge" / "msm"
TOPICS = sorted((ROOT / "topics").glob("*.md"))
FAQS = sorted((ROOT / "faq").glob("*.md"))
KEYS = {"id", "title", "aliases", "url", "chat", "tools", "sources", "verified_at"}
TOPIC_IDS = {"navigation-overview", "dashboard", "machine-list", "machine-detail-calibration", "machine-archive",
             "calibration-plan", "trace-diagram-capability", "msa-machine", "msa-plan-judgement",
             "system-admin-permission", "system-admin-department", "alert-emails", "permissions-matrix",
             "website-profile-password", "website-language", "website-menu-search",
             "website-notifications", "website-table-tools", "website-exports-downloads"}
FAQ_IDS = {"judge-before-calibration", "judge-draft-not-in-history", "judge-fail-reschedule",
           "expiring-soon-rule", "alert-email-timing", "msa-link-from-msm", "department-delete-blocked",
           "change-password-how", "forgot-password-status", "logout-how", "export-excel-how"}

def _routes():
    lines = (ROOT / "routes.txt").read_text(encoding="utf-8").splitlines()
    return {ln.split("\t")[0] for ln in lines if ln.strip() and not ln.startswith("#")}

def test_file_sets_exact():
    assert {p.stem for p in TOPICS} == TOPIC_IDS
    assert {p.stem for p in FAQS} == FAQ_IDS

def test_routes_closed_list():
    assert _routes() == {
        "/login", "/app/home-page/",
        "/app/msm-machine/", "/app/msm-machine/msm-machine-list",
        "/app/msm-machine/msm-machine-list/msm-machine-detail",
        "/app/msm-machine/msm-machine-list/msm-machine-calibration",
        "/app/msm-machine/msm-machine-list/msm-machine-history",
        "/app/msm-machine/msm-calib-trace-diagram", "/app/msm-machine/msm-machine-archive",
        "/app/msm-machine/msa-plan", "/app/msm-machine/msa-plan/msa-plan-detail",
        "/app/msm-machine/msa-machine-list", "/app/msm-machine/msa-machine-list/msa-machine-detail",
        "/app/msm-machine/msa-machine-archive", "/app/system-management/"}

@pytest.mark.parametrize("path", TOPICS + FAQS, ids=lambda p: f"{p.parent.name}/{p.stem}")
def test_file_valid(path):
    text = path.read_text(encoding="utf-8")
    meta, body = frontmatter.parse(text)
    is_faq = path.parent.name == "faq"
    assert KEYS | ({"topic"} if is_faq else set()) <= set(meta)
    assert meta["id"] == path.stem
    assert meta["chat"] in ("none", "read", "write")
    assert meta["url"] == "" or meta["url"] in _routes()
    assert isinstance(meta["aliases"], list) and isinstance(meta["tools"], list)
    assert all(t in REGISTRY for t in meta["tools"])
    if is_faq:
        assert meta["topic"] in TOPIC_IDS and meta["url"] == "" and meta["tools"] == [] and meta["chat"] in ("none", "read")
    else:
        assert "## " in body
    assert "http" not in text
    assert not kb._SECRET_KV.search(text)

def test_dashboard_cards_real_chips():
    text = (ROOT / "topics" / "dashboard.md").read_text(encoding="utf-8")
    meta, body = frontmatter.parse(text)
    assert meta["title"] == "Thẻ tổng quan trên Danh sách thiết bị"
    for chip in ("Tổng số thiết bị", "Còn hạn", "Sắp đến hạn", "Đang hiệu chuẩn", "Quá hạn", "Không cần hiệu chuẩn"):
        assert chip in body, chip
    for gone in ("Thanh lý", "Hỏng", "Chưa sử dụng"):
        assert gone not in body, gone

def test_permissions_scoped_to_real_menu():
    for stem in ("permissions-matrix", "system-admin-permission"):
        text = (ROOT / "topics" / f"{stem}.md").read_text(encoding="utf-8")
        assert "xem được mọi màn hình" not in text, stem
        assert "màn hình MSM và MSA" in text, stem
        assert "Quản lý người dùng" in text and "chỉ hiện" in text, stem
    assert "HAS_PERMISSION" in (ROOT / "topics" / "system-admin-permission.md").read_text(encoding="utf-8")

def test_navigation_menu_structure():
    text = (ROOT / "topics" / "navigation-overview.md").read_text(encoding="utf-8")
    assert "hai phân hệ" not in text
    assert "tab" in text.lower()
    assert "Trang chủ" in text

def test_alert_email_flag_named():
    assert "SEND_EMAIL" in (ROOT / "topics" / "alert-emails.md").read_text(encoding="utf-8")

def _body(kind, stem):
    return frontmatter.parse((ROOT / kind / f"{stem}.md").read_text(encoding="utf-8"))[1]

def test_password_steps_stated():
    for kind, stem in (("topics", "website-profile-password"), ("faq", "change-password-how")):
        body = _body(kind, stem)
        assert "8 ký tự" in body, stem
        assert "chưa có chức năng đổi mật khẩu" not in body.lower(), stem

def test_forgot_password_says_not_working():
    body = _body("faq", "forgot-password-status")
    assert "chưa hoạt động" in body

def test_menu_search_not_tabs():
    body = _body("topics", "website-menu-search")
    assert "không tìm" in body and "tab" in body.lower()

def test_no_dev_account_in_kb():
    for p in list(TOPICS) + list(FAQS):
        assert "minhadmin" not in p.read_text(encoding="utf-8"), p.name

