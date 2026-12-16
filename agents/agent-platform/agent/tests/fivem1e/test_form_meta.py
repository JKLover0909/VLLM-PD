"""explain_field: field meaning from the web form metadata (C13, design rev2)."""
from domain.fivem1e.tools.form_meta import explain_field
from fivem1e_fakes import FakeReadSession

from domain.fivem1e.client import Fivem1eClient


def make_client() -> Fivem1eClient:
    return Fivem1eClient(token="tok", session=FakeReadSession())


def test_explain_field_select_options():
    out = explain_field(make_client(), "Department")
    assert out == {
        "field": "Department",
        "label": "Công đoạn",
        "type": "select",
        "options": [{"value": "C04", "label": "Ép / Pressing"}],
        "source": "web_form",
    }


def test_explain_field_missing():
    out = explain_field(make_client(), "Not_A_Real_Field")
    assert out == {"note": "Chưa có thông tin"}
