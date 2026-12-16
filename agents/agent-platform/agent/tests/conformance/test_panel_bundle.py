"""Conformance: shared panel base + per-domain subclasses served as one bundle.

Pins the layout, config/hook contract, bundle assembly and unchanged network contract.
Behavioural tests live in ``tests/msm`` and ``tests/abnormal``.
"""
from __future__ import annotations

import re

import pytest

from conftest import AGENT_ROOT
from apps._shared.panel_bundle import read_panel_bundle

WEB = AGENT_ROOT / "web"
BASE = WEB / "_shared" / "agent-panel-base.js"
DOMAINS = {
    "msm": {"panel": WEB / "msm" / "msm-agent-panel.js", "tag": "msm-agent-panel",
            "cls": "MsmAgentPanel", "event": "msm-agent"},
    "abnormal": {"panel": WEB / "abnormal" / "abnormal-agent-panel.js", "tag": "abnormal-agent-panel",
                 "cls": "AbnormalAgentPanel", "event": "abnormal-agent"},
}
EMOJI = re.compile(r"[\U0001F300-\U0001F6FF\U0001F900-\U0001F9FF⛶↻]")
CONFIG_KEYS = ("domain", "title", "fabLabel", "color", "storageKey", "tokenKey", "apiBase")
HOOKS = ("pageContext(", "chips(", "navigateForm(")


def test_base_file_exists():
    assert BASE.is_file(), "shared base must live at agent/web/_shared/agent-panel-base.js"
    assert BASE.read_text("utf-8").lstrip().startswith("/**")
    assert not re.search(r"^export ", BASE.read_text("utf-8"), re.MULTILINE), \
        "bundle is concatenated, base must not use export"


@pytest.mark.parametrize("domain", sorted(DOMAINS))
def test_subclass_config_and_hooks(domain):
    text = DOMAINS[domain]["panel"].read_text("utf-8")
    assert f"extends AgentPanelBase" in text
    assert f"class {DOMAINS[domain]['cls']} extends AgentPanelBase" in text
    config = re.search(r"static config = \{(.*?)\};", text, re.DOTALL)
    assert config, "subclass must declare static config"
    for key in CONFIG_KEYS:
        assert re.search(rf"\b{key}\s*:", config.group(1)), f"{domain} config missing {key}"
    for hook in HOOKS:
        assert hook in text, f"{domain} must implement {hook}"


@pytest.mark.parametrize("domain", sorted(DOMAINS))
def test_bundle_is_base_then_subclass(domain):
    base_text = BASE.read_text("utf-8")
    panel = DOMAINS[domain]["panel"]
    bundle = read_panel_bundle(BASE, panel)
    assert bundle.startswith(base_text)
    assert f"class {DOMAINS[domain]['cls']} extends AgentPanelBase" in bundle
    assert not EMOJI.search(bundle), f"{domain} bundle contains decorative emoji"


@pytest.mark.parametrize("domain", sorted(DOMAINS))
def test_routes_serve_the_bundle(domain):
    server = AGENT_ROOT / "apps" / domain / "server.py"
    text = server.read_text("utf-8")
    assert '/agent/panel.js' in text
    assert "read_panel_bundle" in text, f"{domain} route must concatenate base + subclass"
    assert "agent-panel-base.js" in text
    demo = WEB / domain / ("demo.html" if domain == "msm" else "abnormal-demo.html")
    html = demo.read_text("utf-8")
    assert html.count('<script type="module"') == 1
    assert 'src="/agent/panel.js"' in html


@pytest.mark.parametrize("domain", sorted(DOMAINS))
def test_http_contract_unchanged(domain):
    bundle = read_panel_bundle(BASE, DOMAINS[domain]["panel"])
    base_text = BASE.read_text("utf-8")
    for path in ("/chat", "/login", "/upload", "/feedback", "/lookup", "/reset", "/confirm", "/cancel", "/form"):
        assert path in bundle, f"{domain} bundle lost endpoint {path}"
    if domain == "abnormal":
        assert "/stop" in bundle
    # ask/data-changed are built from the domain prefix in the base; navigate is literal in the subclass.
    assert "-agent:ask" in base_text and "-agent:data-changed" in base_text
    assert f"domain: '{domain}'" in bundle
    assert f"{DOMAINS[domain]['event']}:navigate" in bundle
