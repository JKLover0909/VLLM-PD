import json
from pathlib import Path
FIX = Path(__file__).parent / "fixtures"

def test_anchor_shape():
    a = json.loads((FIX / "anchor.json").read_text())
    assert a["as_of_date"] == "2026-12-08"
    assert a["data_max_at"] == "2026-12-08T14:40:13"

def test_every_list_envelope_has_total_and_anchor():
    envs = json.loads((FIX / "envelopes.json").read_text())
    for slug, env in envs.items():
        assert env["total"] >= len(env["items"]), slug
        assert env["as_of_date"] == "2026-12-08", slug
