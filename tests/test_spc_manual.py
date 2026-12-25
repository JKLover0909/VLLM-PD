"""Questions about using the SPC web are answered from the MKAC manual."""

import json
from pathlib import Path

from src.api import work_agent

MANIFEST = Path(__file__).resolve().parents[1] / "config" / "mkac_manifest.json"
FILENAME = "19. Huong dan SPC MKHC su dung MES.pdf"


def test_manual_is_listed_for_signed_in_users():
    documents = json.loads(MANIFEST.read_text(encoding="utf-8"))["documents"]
    entry = next(item for item in documents if item["filename"] == FILENAME)
    assert entry["status"] == "active"
    assert entry["access_level"] == "internal"


def test_work_routes_spc_how_to_questions_to_company_docs():
    description = work_agent.TOOL_BY_NAME["company_docs"].description
    assert "SPC" in description
    assert "cách sử dụng web SPC" in work_agent.SYSTEM
    assert "bằng tiếng Việt" in work_agent.SYSTEM
