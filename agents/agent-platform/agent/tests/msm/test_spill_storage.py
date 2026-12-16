import json
import time

from domain.msm.tools import views
from domain.msm import config


def test_spill_storage_save_and_sweep(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    data = {"machines": [{"id": i} for i in range(100)]}
    spill_id = views.save_spill(data)
    assert spill_id.startswith("spill_")

    spill_file = tmp_path / "cache" / "spill" / f"{spill_id}.json"
    assert spill_file.is_file()
    assert json.loads(spill_file.read_text(encoding="utf-8")) == data

    # Test sweep doesn't delete fresh files
    views._sweep_spill(ttl_s=3600)
    assert spill_file.is_file()

    # Test sweep deletes expired files
    views._sweep_spill(ttl_s=-1)
    assert not spill_file.exists()


def test_tool_message_spills_oversized_payload(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    out = {"machines": [[f"M{i:03d}", "x" * 300] for i in range(50)], "count": 50}
    msg = views.tool_message(out)
    parsed = json.loads(msg)
    assert "spill_id" in parsed
    assert parsed["count"] == 50
    assert parsed["truncated"] is True
    assert parsed.get("error") is None
