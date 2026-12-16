"""Conformance (018): every ui_action type the MSM backend can emit is handled by the MSM widget,
and the shared base stays domain-neutral (table/menu adapter lives only in the MSM subclass)."""
from __future__ import annotations

import re
import pytest

from conftest import AGENT_ROOT

WEB = AGENT_ROOT / "web"
UI_PY = AGENT_ROOT / "domain" / "msm" / "tools" / "ui.py"
NODES_PY = AGENT_ROOT / "domain" / "msm" / "graph" / "nodes.py"


def _emitted_types() -> set[str]:
    types = set(re.findall(r'"ui_action":\s*\{"type":\s*"(\w+)"', UI_PY.read_text("utf-8")))
    types |= set(re.findall(r'"type":\s*"(highlight)"', NODES_PY.read_text("utf-8")))
    return types


def test_msm_backend_ui_action_types_are_handled_by_msm_widget():
    types = _emitted_types()
    wave_ab = {"language", "history", "table", "menu"}
    assert wave_ab <= types
    panel = (WEB / "msm" / "msm-agent-panel.js").read_text("utf-8")
    for t in wave_ab:
        assert f"a.type === '{t}'" in panel, f"msm widget does not handle ui_action type {t}"


def test_deepdom_ui_action_types_are_handled_by_msm_widget():
    types = _emitted_types()
    deepdom_types = {"language", "history", "table", "menu", "highlight", "point", "notifications", "menu_search"}
    assert deepdom_types <= types
    panel = (WEB / "msm" / "msm-agent-panel.js").read_text("utf-8")
    for t in deepdom_types:
        assert f"a.type === '{t}'" in panel, f"msm widget does not handle ui_action type {t}"


def test_wave_d_ui_action_types_are_handled_by_msm_widget():
    types = _emitted_types()
    wave_d = {"logout", "mark_all_read"}
    assert wave_d <= types
    panel = (WEB / "msm" / "msm-agent-panel.js").read_text("utf-8")
    for t in wave_d:
        assert f"a.type === '{t}'" in panel, f"msm widget does not handle ui_action type {t}"


def test_table_adapter_not_in_shared_base_or_abnormal():
    for path in (WEB / "_shared" / "agent-panel-base.js", WEB / "abnormal" / "abnormal-agent-panel.js"):
        text = path.read_text("utf-8")
        for token in ("m-advance-table", "query-params-changed", "_toogleMinimized", "deepFind"):
            assert token not in text, f"{path.name} must not contain {token}"
