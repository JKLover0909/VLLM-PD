"""Owner rule: no decorative icons in user-visible strings (002 F0)."""
import re
from pathlib import Path

AGENT = Path(__file__).resolve().parents[2]
FILES = ["apps/msm/chainlit_app.py", "apps/msm/chainlit_ui.py", "apps/msm/form_props.py", "apps/msm/chainlit.md",
         "apps/msm/public/elements/ActionForm.jsx", "web/_shared/agent-panel-base.js",
         "web/msm/msm-agent-panel.js", "domain/msm/agent.py",
         "domain/msm/graph/nodes.py", "domain/msm/guards.py", "domain/msm/streaming.py",
         "domain/msm/tools/read.py", "domain/msm/tools/write.py", "domain/msm/insight/digest.py",
         "domain/msm/feedback.py", "domain/msm/forms.py"]
ICONS = re.compile("[\u2300-\u27bf\u2b00-\u2bff\U0001f000-\U0001faff\ufe0f]")


def test_no_decorative_icons():
    found = {f: ICONS.findall((AGENT / f).read_text(encoding="utf-8")) for f in FILES}
    assert {f: c for f, c in found.items() if c} == {}
