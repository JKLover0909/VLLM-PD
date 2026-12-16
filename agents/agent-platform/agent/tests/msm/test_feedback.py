"""FeedbackStore (SQLite riêng) + CLI xuất góp ý CSV/JSONL."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "apps" / "msm"))
import feedback_export  # noqa: E402

from domain.msm.feedback import FeedbackStore  # noqa: E402


def _row(**over):
    row = {"username": "admin", "thread_id": "admin:a", "message_id": "m1", "score": -1,
           "comment": "sai số", "question": "Máy nào quá hạn?", "answer": "Có 3 máy.",
           "tool_calls": [{"tool": "get_overdue", "args": {}, "error": None}]}
    row.update(over)
    return row


def test_add_all_roundtrip(tmp_path):
    store = FeedbackStore(tmp_path / "feedback.sqlite")
    new_id = store.add(**_row())

    assert new_id == 1
    rows = store.all()
    assert len(rows) == 1
    row = rows[0]
    assert row["id"] == new_id
    assert row["ts"]
    assert row["username"] == "admin"
    assert row["thread_id"] == "admin:a"
    assert row["message_id"] == "m1"
    assert row["score"] == -1
    assert row["comment"] == "sai số"
    assert row["question"] == "Máy nào quá hạn?"
    assert row["answer"] == "Có 3 máy."
    assert json.loads(row["tool_calls_json"]) == [{"tool": "get_overdue", "args": {}, "error": None}]


def test_two_instances_share_file(tmp_path):
    path = tmp_path / "feedback.sqlite"
    FeedbackStore(path).add(**_row(message_id="m1"))
    second = FeedbackStore(path)
    second.add(**_row(message_id="m2", score=1, comment=None))

    assert [r["message_id"] for r in second.all()] == ["m1", "m2"]


def test_export_csv(tmp_path, capsys):
    path = tmp_path / "feedback.sqlite"
    FeedbackStore(path).add(**_row())

    assert feedback_export.main(["--format", "csv", "--db", str(path)]) == 0

    out = capsys.readouterr().out
    lines = out.strip().splitlines()
    assert lines[0].split(",")[:4] == ["id", "ts", "username", "thread_id"]
    assert "tool_calls_json" in lines[0]
    assert "admin:a" in lines[1]
    assert "Máy nào quá hạn?" in lines[1]


def test_export_jsonl(tmp_path, capsys):
    path = tmp_path / "feedback.sqlite"
    FeedbackStore(path).add(**_row())

    assert feedback_export.main(["--format", "jsonl", "--db", str(path)]) == 0

    line = capsys.readouterr().out.strip()
    row = json.loads(line)
    assert row["message_id"] == "m1"
    assert json.loads(row["tool_calls_json"])[0]["tool"] == "get_overdue"


def test_export_unknown_format(tmp_path):
    with pytest.raises(SystemExit):
        feedback_export.main(["--format", "xml", "--db", str(tmp_path / "x.sqlite")])


def test_delete_for_thread(tmp_path):
    path = tmp_path / "feedback.sqlite"
    store = FeedbackStore(path)
    store.add(**_row(thread_id="admin:t1", message_id="m1"))
    store.add(**_row(thread_id="admin:t1", message_id="m2"))
    store.add(**_row(thread_id="admin:t2", message_id="m3"))

    deleted = store.delete_for_thread("admin:t1")
    assert deleted == 2
    rows = store.all()
    assert len(rows) == 1
    assert rows[0]["thread_id"] == "admin:t2"
    assert rows[0]["message_id"] == "m3"

