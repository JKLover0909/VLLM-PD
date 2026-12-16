"""Unit tests cho Web Component Panel assets và UX."""
from __future__ import annotations

import re
from pathlib import Path

from panel_bundle import PANEL_JS, panel_bundle

DEMO_HTML = Path(__file__).resolve().parents[2] / "web" / "abnormal" / "abnormal-demo.html"


def test_panel_asset_size():
    content = panel_bundle()
    size_bytes = len(content.encode("utf-8"))
    # Ceiling applies to the served bundle (shared base + Abnormal subclass); the shared
    # base is amortised across domains. Raised to 57,000 bytes for per-reload session IDs.
    assert size_bytes <= 57000, f"Abnormal panel bundle size {size_bytes} vượt quá giới hạn 57,000 bytes"
    assert len(PANEL_JS.read_text("utf-8").encode("utf-8")) <= 8000, "Abnormal subclass phải gọn"


def test_panel_no_decorative_emoji():
    content = panel_bundle()
    emoji_pattern = re.compile(r"[\U0001F300-\U0001F6FF\U0001F900-\U0001F9FF\u26F6\u21BB]")
    assert not emoji_pattern.search(content)


def test_panel_svg_icons():
    content = panel_bundle()
    assert "ICON_ATTACH" in content
    assert "ICON_SEND" in content
    assert "ICON_STOP" in content
    assert "ICON_COPY" in content
    assert "ICON_CHECK" in content
    assert "ICON_RESET" in content
    assert "ICON_EXPAND" in content
    assert "ICON_CLOSE" in content


def test_panel_table_tsv_and_stop():
    content = panel_bundle()
    assert "tableToTsv" in content
    assert "copyText" in content
    assert "streamAnswer" in content
    assert "this.abortCtrl" in content
    assert "this.stopRequested" in content


def test_panel_session_id_assets():
    content = panel_bundle()
    assert "session_id" in content
    assert "rotateSession" in content
    assert "getRandomValues" in content
    assert "session_id: this.sessionId, ...(body || {})" in content


def test_abnormal_reset_sends_reset_before_rotating_session():
    sub = PANEL_JS.read_text("utf-8")
    body = sub.split("  resetChat() {", 1)[1].split("  loginTitle()", 1)[0]
    assert body.index("if (this.busy) return;") < body.index("this.api('/reset'")
    assert body.index("this.api('/reset'") < body.index("this.rotateSession()")


def test_abnormal_stop_uses_api_with_fresh_signal():
    sub = PANEL_JS.read_text("utf-8")
    body = sub.split("  stop() {", 1)[1].split("  resetChat()", 1)[0]
    assert "this.api('/stop', {}, new AbortController().signal)" in body
    assert "abortCtrl" not in body
    assert "fetch(" not in body
