import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "apps" / "msm"))
import form_props  # noqa: E402
from domain.msm import forms  # noqa: E402


def test_build_new_form():
    f = {"kind": "judge", "schema": forms.form_schema("judge"), "initial": {"machine_id": "M1"}}
    p = form_props.build(f)
    assert p["title"] == "Phán định" and p["submit_label"] == "Xem trước"
    assert p["errors"] == {} and p["action_id"] is None
    json.dumps(p)


def test_build_for_card():
    prev = {"action_id": "a9", "kind": "change_status",
            "params": {"machine_id": "M1", "status": "Scrap", "has_attachment": False}}
    p = form_props.build_for_card(prev)
    assert p["action_id"] == "a9" and p["submit_label"] == "Cập nhật thẻ"
    assert p["initial"] == {"machine_id": "M1", "status": "Scrap"}
    assert form_props.build_for_card({"action_id": "a1", "kind": "archive", "params": {}}) is None
