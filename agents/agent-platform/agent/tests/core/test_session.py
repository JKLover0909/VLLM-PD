"""Session thread ID validation and idle timeout helpers."""
import datetime as dt
import pytest

from agent_core.session import is_session_stale, make_thread_id


def test_make_thread_id_with_and_without_session():
    assert make_thread_id("admin", "panel", None) == "admin:panel"
    assert make_thread_id("admin", "panel", "") == "admin:panel"
    assert make_thread_id("admin", "panel", "ab12_cd-34") == "admin:panel:ab12_cd-34"


@pytest.mark.parametrize("bad_sid", ["../x", "a b", "abc\n", "x" * 65, "a:b"])
def test_make_thread_id_rejects_invalid_session_id(bad_sid):
    with pytest.raises(ValueError):
        make_thread_id("admin", "panel", bad_sid)


def test_is_session_stale_aware_and_naive_timestamps():
    tz = dt.timezone(dt.timedelta(hours=7))
    now_aware = dt.datetime(2026, 11, 11, 17, 0, 0, tzinfo=tz)
    fresh_aware = "2026-11-11T16:40:00+07:00"
    stale_aware = "2026-11-11T16:20:00+07:00"
    fresh_naive = "2026-11-11T16:45:00"
    stale_naive = "2026-11-11T16:15:00"

    assert is_session_stale(None, now=now_aware) is False
    assert is_session_stale("not-a-date", now=now_aware) is False
    assert is_session_stale(fresh_aware, now=now_aware) is False
    assert is_session_stale(stale_aware, now=now_aware) is True
    assert is_session_stale(fresh_naive, now=now_aware) is False
    assert is_session_stale(stale_naive, now=now_aware) is True


def test_is_session_stale_naive_now_with_aware_timestamp():
    now_naive = dt.datetime(2026, 11, 11, 17, 0, 0)
    fresh_aware = "2026-11-11T16:40:00+07:00"
    stale_aware = "2026-11-11T16:20:00+07:00"

    assert is_session_stale(fresh_aware, now=now_naive) is False
    assert is_session_stale(stale_aware, now=now_naive) is True


def test_is_session_stale_defaults_now_matching_timestamp_tz():
    tz = dt.timezone(dt.timedelta(hours=7))
    fresh_aware = (dt.datetime.now(tz) - dt.timedelta(minutes=5)).isoformat(timespec="seconds")
    stale_aware = (dt.datetime.now(tz) - dt.timedelta(minutes=45)).isoformat(timespec="seconds")
    fresh_naive = (dt.datetime.now() - dt.timedelta(minutes=5)).isoformat(timespec="seconds")
    stale_naive = (dt.datetime.now() - dt.timedelta(minutes=45)).isoformat(timespec="seconds")

    assert is_session_stale(fresh_aware) is False
    assert is_session_stale(stale_aware) is True
    assert is_session_stale(fresh_naive) is False
    assert is_session_stale(stale_naive) is True
