"""Web read endpoints on Fivem1eClient: dynamics allow-list, search options, form meta, i18n."""
import inspect

import pytest

from domain.fivem1e import client as client_module
from domain.fivem1e.client import Fivem1eApiError, Fivem1eClient
from fivem1e_fakes import FakeReadSession, FORM_FIELDS, SEARCH_OPTION_VALUE


def make_client() -> tuple[Fivem1eClient, FakeReadSession]:
    session = FakeReadSession()
    client = Fivem1eClient(token="tok", session=session)
    return client, session


def test_dynamics_rejects_non_allowlisted_action():
    client, session = make_client()
    for action in ("approve", "add", "backStep", "upload_file", "mail-send",
                   "COR_CP_00_EDIT"):  # B1: profile action stays closed (C15 not implemented)
        with pytest.raises(Fivem1eApiError):
            client._dynamics(action, {})
    assert not [url for url, _ in session.posts if url.endswith("/api/dynamics")]


def test_search_options_parses_option_value_json():
    client, _ = make_client()
    out = client.search_options()
    assert [row["field"] for row in out] == [row["Field"] for row in SEARCH_OPTION_VALUE]
    assert len(out) == 9
    assert {"field", "label", "type"} == set(out[0].keys())
    lot = next(row for row in out if row["field"] == "Lot_Id")
    assert lot["label"] == "Lot"
    # R6: the Department option carries a raw SQL string in other keys; it must never surface.
    assert "SELECT" not in str(out)


def test_search_options_cached():
    client, session = make_client()
    client.search_options()
    client.search_options()
    assert len([url for url, _ in session.posts if url.endswith("/api/dynamics")]) == 1


def test_form_meta_rejects_unknown_form_id():
    client, session = make_client()
    with pytest.raises(Fivem1eApiError):
        client.form_meta("QMS_OTHER")
    assert not [url for url, _ in session.posts if "htmlForm" in url]


def test_form_meta_reads_qms_5m1e():
    client, _ = make_client()
    out = client.form_meta()
    assert [row["field"] for row in out] == [row["Field_Name"] for row in FORM_FIELDS]
    assert out[1]["options"] == [{"value": "C04", "label": "Ép / Pressing"}]


def test_i18n_returns_the_vi_column_only():
    client, _ = make_client()
    out = client.i18n()
    assert out == {"5m1e.rank": "Hạng", "5m1e.department": "Công đoạn"}


def test_no_upload_or_write_path_in_client():
    """Design rev2: no upload/write action name anywhere in client.py (request paths included)."""
    source = inspect.getsource(client_module)
    for word in ("upload", "approve", "backstep", "restore", "archive"):
        assert word not in source.lower(), word
    for token in ("'add'", '"add"', "/add"):
        assert token not in source, token
