"""Agent-facing batch, preflight and offline replay contracts."""

import json
from threading import Event

import pandas as pd
import pytest

from omnifinan import catalog, data
from omnifinan.data import queries
from omnifinan.data.providers import us_market

A, B = "US:STOCK:AAPL", "US:STOCK:MSFT"
US = dict(source="yahoo", start="2024-07-03", end="2024-07-06")
SPOT = "BINANCE:SPOT:BTC/USDT"


def _history(symbol, q):
    return pd.DataFrame(
        {
            "Open": [101, 102],
            "High": [103, 104],
            "Low": [99, 100],
            "Close": [101, 102],
            "Volume": [100, 200],
        },
        index=pd.DatetimeIndex(["2024-07-03", "2024-07-05"], tz="America/New_York"),
    )


def test_plan_and_replay_without_network_or_writes(tmp_path, monkeypatch):
    root = tmp_path / "bars"
    monkeypatch.setattr(us_market, "_history", _history)
    initial = data.plan_bars([A, B], cache=root, min_bars=3, **US)
    assert not initial["can_query"] and initial["expected"] == 2
    assert initial["issues"][0]["code"] == "incomplete"
    assert initial["network_subjects"] == [A, B]
    assert not root.exists()
    fresh = data.bars(A, cache=root, **US).require_complete()
    assert fresh.coverage[A]["cache"] == {"status": "miss", "fetched_rows": 2, "reused_rows": 0}

    def forbidden(*args, **kwargs):
        pytest.fail("offline call contacted the provider or tried to write")

    def snapshot():
        return {p: p.stat().st_mtime_ns for p in root.rglob("*")}

    monkeypatch.setattr(us_market, "_history", forbidden)
    monkeypatch.setattr("omnifinan.data.storage._write_lock", forbidden)
    before = snapshot()
    plan = data.plan_bars([A, B], cache=root, min_bars=2, **US)
    assert plan["can_query"] and plan["network_subjects"] == [B]
    assert plan["subjects"][A]["cached_rows"] == 2
    assert plan["subjects"][B]["missing_count"] == 2
    assert data.plan_bars(A, cache=root, refresh=True, **US)["network_subjects"] == [A]
    offline = data.plan_bars([A, B], cache=root, cache_only=True, **US)
    assert not offline["can_query"] and not offline["network_subjects"]
    assert offline["issues"][0]["code"] == "cache_miss"
    assert offline["issues"][0]["subject"] == B
    json.dumps(offline, allow_nan=False)
    with pytest.raises(data.CacheMiss) as missed:
        data.bars(B, cache=root, cache_only=True, **US)
    assert missed.value.as_dict()["subject"] == B
    replay = data.bars([B, A], cache=root, cache_only=True, workers=2, allow_partial=True, **US)
    assert not catalog.summarize(replay, limit=0)["complete"]
    pd.testing.assert_frame_equal(fresh.frame, replay.frame)
    assert replay.coverage[A]["cache"] == {"status": "hit", "fetched_rows": 0, "reused_rows": 2}
    assert replay.issues == [missed.value.as_dict()]
    with pytest.raises(data.IncompleteData) as failure:
        replay.require_complete()
    assert failure.value.as_dict()["issues"] == replay.issues
    assert before == snapshot()


def test_plan_keeps_basis_and_corrupt_cache_separate(tmp_path, monkeypatch):
    monkeypatch.setattr(us_market, "_history", _history)
    data.bars(A, cache=tmp_path, **US)
    file = next(tmp_path.rglob("*.json"))
    file.write_text("{", encoding="utf-8")
    plan = data.plan_bars(A, cache=tmp_path, **US)
    assert not plan["can_query"]
    assert plan["issues"][0]["code"] == "cache_error"
    assert not plan["network_subjects"]
    other = data.plan_bars(A, cache=tmp_path, price_basis="dividend_adjusted", **US)
    assert other["network_subjects"] == [A]
    assert other["subjects"][A]["status"] == "miss"
    with pytest.raises(data.CacheError) as failure:
        data.bars(A, cache=tmp_path, cache_only=True, **US)
    assert failure.value.as_dict()["code"] == "cache_error"


def test_invalid_batch_members_are_rejected_before_io(monkeypatch, tmp_path):
    def forbidden(*args, **kwargs):
        pytest.fail("invalid batch issued a request")

    monkeypatch.setattr(us_market, "_history", forbidden)
    for workers in (True, 0, -1, 1.2):
        with pytest.raises(ValueError, match="workers"):
            data.bars(A, workers=workers, **US)
    with pytest.raises(ValueError, match="Duplicate"):
        data.bars([A, A.lower()], workers=2, cache=tmp_path, **US)
    with pytest.raises(data.UnsupportedQuery) as wrong_source:
        data.bars([A, SPOT], workers=2, **US)
    assert wrong_source.value.as_dict()["subject"] == SPOT
    plan = data.plan_bars([A, SPOT], **US)
    assert not plan["can_query"] and plan["issues"] == [wrong_source.value.as_dict()]
    assert not list(tmp_path.iterdir())
    crypto = dict(source="binance", start="2024-04-01", end="2024-04-03")
    with pytest.raises(ValueError, match="Duplicate"):
        data.bars([SPOT, "binance:spot:btcusdt"], **crypto)
    assert not data.plan_bars(SPOT, price_basis="mark", **crypto)["can_query"]
    for query in (data.plan_bars, data.bars):
        with pytest.raises(data.UnsupportedQuery) as invalid:
            query(A, source="yahoo", start="2024-07-04", end="2024-07-05", price_basis="raw")
        assert invalid.value.as_dict()["source"] == "yahoo"
        assert invalid.value.as_dict()["dataset"] == "bars"
        with pytest.raises(ValueError, match="cache_only"):
            query(A, cache_only=True, **US)
        with pytest.raises(ValueError, match="cache_only"):
            query(A, cache_only=True, cache=tmp_path, refresh=True, **US)


def test_concurrent_completion_keeps_request_order_and_failure_details(monkeypatch):
    finished = Event()

    def read(query):
        if query.subject == "FRED:FIRST":
            assert finished.wait(5), "second worker did not start"
        elif query.subject == "FRED:BAD":
            finished.set()
            raise data.DataError("malformed response")
        return pd.DataFrame({"series_id": [query.subject], "value": [1.0]})

    monkeypatch.setitem(queries._READERS, ("fred_csv", "macro"), read)
    ids = ["FRED:FIRST", "FRED:BAD", "FRED:LAST"]
    params = dict(start="2024-01-01", end="2024-03-01", source="fred_csv")
    result = data.macro(ids, workers=2, allow_partial=True, **params)
    assert list(result.coverage) == ids
    assert result.frame.series_id.tolist() == [ids[0], ids[2]]
    issue = result.issues[0]
    assert issue["subject"] == ids[1] and issue["dataset"] == "macro" and issue["hint"]
    assert issue["code"] == "source_error" and issue["source"] == "fred_csv"
    with pytest.raises(data.DataError) as failure:
        data.macro(ids, workers=2, **params)
    assert failure.value.as_dict() == issue
    with pytest.raises(data.IncompleteData) as failed:
        data.macro(ids[1], allow_partial=True, **params)
    assert failed.value.as_dict()["issues"] == [issue]


def test_preflight_checks_the_actual_completed_grid(tmp_path):
    options = dict(
        source="binance", interval="1h", start="2024-05-02T00:10Z", end="2024-05-02T03:15Z"
    )
    plan = data.plan_bars(SPOT, **options)
    assert plan["expected"] == 2
    assert plan["network_subjects"] == [SPOT]
    holiday = dict(start="2024-07-04", end="2024-07-05", source="yahoo", cache=tmp_path)
    plan = data.plan_bars(A, **holiday)
    assert not plan["can_query"] and plan["expected"] == 0
    assert plan["subjects"][A]["status"] == "no_sessions"
    assert not plan["network_subjects"]
    short = {**options, "end": "2024-05-02T01:45Z"}
    assert data.plan_bars(SPOT, **short)["expected"] == 0
    empty = data.bars(SPOT, **short, cache=tmp_path, cache_only=True).require_complete()
    assert empty.frame.empty and empty.coverage[SPOT]["cache"]["status"] == "no_sessions"


def test_preflight_preserves_submicrosecond_window_boundaries():
    start = "2024-05-02T08:00:00.000000001+08:00"
    options = dict(source="binance", interval="1h", end="2024-05-02T02:00Z")
    plan = data.plan_bars(SPOT, start=start, **options)
    assert plan["expected"] == 1
    assert plan == data.plan_bars(SPOT, start=pd.Timestamp(start), **options)
    assert plan == data.plan_bars(SPOT, start=start.replace(".", ","), **options)
    with pytest.raises(ValueError, match="nanosecond"):
        data.plan_bars(SPOT, start="2024-05-02T00:00:00.0000000001Z", **options)


def test_configuration_and_programming_failures_are_distinct(monkeypatch):
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    monkeypatch.delenv("SEC_USER_AGENT", raising=False)
    dates = dict(start="2024-01-01", end="2024-04-01")
    for query, subject in ((data.macro, "FRED:UNRATE"), (data.filings, "0000320193")):
        with pytest.raises(data.MissingConfiguration) as failure:
            query(subject, **dates)
        issue = failure.value.as_dict()
        assert issue["code"] == "missing_config" and issue["subject"] == subject
        assert issue["dataset"] == query.__name__
        json.dumps(issue, allow_nan=False)

    def programming_error(query):
        raise RuntimeError("bad adapter implementation")

    monkeypatch.setitem(queries._READERS, ("fred", "macro"), programming_error)
    with pytest.raises(RuntimeError, match="bad adapter"):
        data.macro(["FRED:A", "FRED:B"], workers=2, allow_partial=True, **dates)
