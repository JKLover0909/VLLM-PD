"""Bundle text = shared base + MSM panel (what /agent/panel.js serves)."""
from pathlib import Path

WEB = Path(__file__).resolve().parents[2] / "web"
BASE_JS = WEB / "_shared" / "agent-panel-base.js"
PANEL_JS = WEB / "msm" / "msm-agent-panel.js"


def panel_bundle() -> str:
    return BASE_JS.read_text("utf-8") + "\n" + PANEL_JS.read_text("utf-8")


def panel_functions() -> str:
    """Base helpers (icons/markdown/TSV/copy/navigation) + MSM link rules, for Node sandboxes."""
    base = BASE_JS.read_text("utf-8")
    sub = PANEL_JS.read_text("utf-8")
    helpers = base[base.find("const ICON_CHAT"):base.find("class AgentPanelBase")]
    rules = sub[sub.find("const MID_RE"):sub.find("class MsmAgentPanel")]
    return helpers + "\n" + rules
