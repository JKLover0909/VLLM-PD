import importlib.util
import socket
import sqlite3
import tarfile
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "migrate_domain_data.py"
_spec = importlib.util.spec_from_file_location("migrate_domain_data", _SCRIPT)
m = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(m)


def make_db(path: Path, tables: dict[str, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    for name, n in tables.items():
        con.execute(f"CREATE TABLE {name} (id INTEGER)")
        con.executemany(f"INSERT INTO {name} VALUES (?)", [(i,) for i in range(n)])
    con.commit()
    con.close()


@pytest.fixture
def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


@pytest.fixture
def src(tmp_path):
    d = tmp_path / "src"
    make_db(d / "threads.sqlite", {"threads_index": 3, "messages": 2})
    (d / "cache").mkdir()
    (d / "cache" / "embeddings.json").write_text("{}")
    return d


def test_copy_verify_then_delete(tmp_path, src, free_port):
    dst = tmp_path / "dst"
    r = m.migrate(src, dst, ["threads.sqlite", "cache"], delete_source=True, ports=(free_port,))
    assert (dst / "threads.sqlite").exists()
    assert (dst / "cache" / "embeddings.json").exists()
    assert not (src / "threads.sqlite").exists()
    assert not (src / "cache").exists()
    expected = {"threads.sqlite": {"threads_index": 3, "messages": 2}}
    assert r["counts_after"] == r["counts_before"] == expected
    assert r["verified"] is True


def test_keep_source_when_not_deleting(tmp_path, src, free_port):
    dst = tmp_path / "dst"
    m.migrate(src, dst, ["threads.sqlite", "cache"], delete_source=False, ports=(free_port,))
    assert (src / "threads.sqlite").exists()
    assert (src / "cache" / "embeddings.json").exists()


def test_refuses_any_overwrite_before_moving(tmp_path, src, free_port):
    dst = tmp_path / "dst"
    (dst / "cache").mkdir(parents=True)
    with pytest.raises(FileExistsError):
        m.migrate(src, dst, ["threads.sqlite", "cache"], delete_source=True, ports=(free_port,))
    assert (src / "threads.sqlite").exists()
    assert not (dst / "threads.sqlite").exists()


def test_sidecars_move_with_db(tmp_path, src, free_port):
    (src / "threads.sqlite-wal").write_bytes(b"wal")
    (src / "threads.sqlite-shm").write_bytes(b"shm")
    dst = tmp_path / "dst"
    r = m.migrate(src, dst, ["threads.sqlite"], delete_source=False, ports=(free_port,))
    for n in ("threads.sqlite", "threads.sqlite-wal", "threads.sqlite-shm"):
        assert n in r["planned"]
        assert (dst / n).exists()


def test_counts_every_table(tmp_path, free_port):
    s = tmp_path / "src"
    make_db(
        s / "threads.sqlite",
        {"threads_index": 25, "messages": 12, "feedbacks": 9, "pending_actions": 0},
    )
    r = m.migrate(s, tmp_path / "dst", ["threads.sqlite"], delete_source=False, ports=(free_port,))
    assert r["counts_before"]["threads.sqlite"] == {
        "threads_index": 25,
        "messages": 12,
        "feedbacks": 9,
        "pending_actions": 0,
    }


def test_dry_run_moves_nothing(tmp_path, src, free_port):
    dst = tmp_path / "dst"
    r = m.migrate(
        src, dst, ["threads.sqlite", "cache"], delete_source=False, dry_run=True, ports=(free_port,)
    )
    assert not dst.exists() or not any(dst.iterdir())
    assert r["copied"] == []
    assert r["planned"] == ["threads.sqlite", "cache"]


def test_refuses_when_port_listening(tmp_path, src):
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    port = srv.getsockname()[1]
    try:
        dst = tmp_path / "dst"
        with pytest.raises(RuntimeError):
            m.migrate(src, dst, ["threads.sqlite"], delete_source=False, ports=(port,))
        assert not dst.exists()
    finally:
        srv.close()


def test_refuses_when_not_enough_space(tmp_path, src, free_port, monkeypatch):
    monkeypatch.setattr(m.shutil, "disk_usage", lambda p: (0, 0, 0))
    dst = tmp_path / "dst"
    with pytest.raises(RuntimeError, match="free space"):
        m.migrate(src, dst, ["threads.sqlite"], delete_source=False, ports=(free_port,))
    assert not dst.exists()


def _boom(*a, **k):
    raise OSError("disk")


def test_exception_during_copy_leaves_dst_clean_and_source_intact(
    tmp_path, src, free_port, monkeypatch
):
    h_db = m.file_hash(src / "threads.sqlite")
    h_c = m.file_hash(src / "cache" / "embeddings.json")
    monkeypatch.setattr(m.shutil, "copytree", _boom)
    dst = tmp_path / "dst"
    with pytest.raises(OSError):
        m.migrate(src, dst, ["threads.sqlite", "cache"], delete_source=True, ports=(free_port,))
    assert not (dst / "threads.sqlite").exists()
    assert not (dst / "cache").exists()
    assert m.file_hash(src / "threads.sqlite") == h_db
    assert m.file_hash(src / "cache" / "embeddings.json") == h_c


def test_rerun_after_failure_succeeds(tmp_path, src, free_port, monkeypatch):
    monkeypatch.setattr(m.shutil, "copytree", _boom)
    dst = tmp_path / "dst"
    with pytest.raises(OSError):
        m.migrate(src, dst, ["threads.sqlite", "cache"], delete_source=True, ports=(free_port,))
    monkeypatch.undo()
    r = m.migrate(src, dst, ["threads.sqlite", "cache"], delete_source=True, ports=(free_port,))
    assert r["verified"] is True
    assert (dst / "threads.sqlite").exists()
    assert (dst / "cache").exists()


def test_verify_mismatch_removes_copies(tmp_path, src, free_port, monkeypatch):
    dst = tmp_path / "dst"
    real = m.table_counts

    def wrapped(db):
        if Path(db).is_relative_to(dst):
            return {}
        return real(db)

    monkeypatch.setattr(m, "table_counts", wrapped)
    with pytest.raises(RuntimeError, match="verify"):
        m.migrate(src, dst, ["threads.sqlite"], delete_source=True, ports=(free_port,))
    assert not (dst / "threads.sqlite").exists()
    assert (src / "threads.sqlite").exists()


def test_hashes_before_sqlite_open(tmp_path, src, free_port, monkeypatch):
    calls = []
    real_hash, real_counts = m.file_hash, m.table_counts

    def h(p):
        calls.append(("hash", Path(p)))
        return real_hash(p)

    def c(p):
        calls.append(("count", Path(p)))
        return real_counts(p)

    monkeypatch.setattr(m, "file_hash", h)
    monkeypatch.setattr(m, "table_counts", c)
    m.migrate(src, tmp_path / "dst", ["threads.sqlite"], delete_source=False, ports=(free_port,))
    on_src = [(i, k) for i, (k, p) in enumerate(calls) if p.is_relative_to(src)]
    first_count = min(i for i, k in on_src if k == "count")
    last_hash = max(i for i, k in on_src if k == "hash")
    assert first_count > last_hash


def test_shm_excluded_from_hash_compare(tmp_path, src, free_port, monkeypatch):
    (src / "threads.sqlite-shm").write_bytes(b"shm")
    real_copy = m.shutil.copy2

    def copy(s, d, *a, **k):
        r = real_copy(s, d, *a, **k)
        if str(d).endswith("-shm"):
            Path(d).write_bytes(b"different")
        return r

    monkeypatch.setattr(m.shutil, "copy2", copy)
    r = m.migrate(
        src, tmp_path / "dst", ["threads.sqlite"], delete_source=False, ports=(free_port,)
    )
    assert r["verified"] is True
    assert "threads.sqlite-shm" in r["copied"]


def test_backup_members_relative(tmp_path, src):
    out = tmp_path / "b.tar.gz"
    n = m.backup(src, ["threads.sqlite", "cache"], out)
    with tarfile.open(out) as t:
        names = t.getnames()
    assert any(x.endswith("threads.sqlite") for x in names)
    assert not any(x.startswith("/") for x in names)
    assert all(x.startswith(("threads.sqlite", "cache")) for x in names)
    assert len(names) == n


def test_verify_detects_file_missing_in_dst(tmp_path, free_port, monkeypatch):
    s = tmp_path / "src"
    (s / "cache").mkdir(parents=True)
    (s / "cache" / "a.json").write_text("{}")
    (s / "cache" / "b.json").write_text("{}")
    real = m.shutil.copytree

    def copytree(src, dst, *a, **k):
        r = real(src, dst, *a, **k)
        Path(dst, "b.json").unlink()
        return r

    monkeypatch.setattr(m.shutil, "copytree", copytree)
    dst = tmp_path / "dst"
    with pytest.raises(RuntimeError, match="verify"):
        m.migrate(s, dst, ["cache"], delete_source=True, ports=(free_port,))
    assert not (dst / "cache").exists()
    assert (s / "cache" / "a.json").exists()
    assert (s / "cache" / "b.json").exists()


@pytest.mark.parametrize("name", ["/etc", "../x", "a/b", ""])
def test_rejects_invalid_names(tmp_path, free_port, name):
    dst = tmp_path / "dst"
    with pytest.raises(ValueError, match="invalid name"):
        m.migrate(tmp_path / "src", dst, [name], delete_source=True, ports=(free_port,))
    assert not dst.exists()


def test_duplicate_names_deduplicated(tmp_path, src, free_port):
    r = m.migrate(
        src, tmp_path / "dst", ["cache", "cache"], delete_source=False, dry_run=True, ports=(free_port,)
    )
    assert r["planned"] == ["cache"]


def test_scan_refs_reports_unresolved(tmp_path):
    ok = tmp_path / "agent/data/uploads/a.bin"
    ok.parent.mkdir(parents=True)
    ok.write_bytes(b"x")
    gone = tmp_path / "agent/data/uploads/b.bin"
    db = tmp_path / "refs.sqlite"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE t (v BLOB)")
    blob = b"\xa4path\xd9" + bytes([len(str(ok))]) + str(ok).encode() + b"\xa3age"
    con.execute("INSERT INTO t VALUES (?)", (blob,))
    con.execute("INSERT INTO t VALUES (?)", (str(gone),))
    con.commit()
    con.close()
    assert m.scan_refs([db])[str(db)] == {"total": 2, "unresolved": [str(gone)]}
