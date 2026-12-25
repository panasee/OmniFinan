"""Read-only coverage checks and cache accounting, independent of the public wrappers."""

import json
from dataclasses import replace

import filelock
import pandas as pd
import pytest

from omnifinan.data.contracts import CacheError, CacheMiss, Query
from omnifinan.data.providers import us_market
from omnifinan.data.storage import inspect_bars_cache, load_bars

_BTC = "BINANCE:SPOT:BTC/USDT"
_AAPL = "US:STOCK:AAPL"


def _blocked(*args, **kwargs):
    pytest.fail("Read-only queries cannot fetch data or acquire a file lock")


def _btc(start, end):
    first = pd.Timestamp("2024-07-02", tz="UTC")
    q = Query(
        _BTC, first + pd.Timedelta(hours=start), first + pd.Timedelta(hours=end), interval="1h"
    )
    return q, "binance", pd.date_range(q.start, q.end, freq=q.step, inclusive="left")


def _aapl(start, end):
    q = Query(
        _AAPL,
        pd.Timestamp(start, tz="UTC"),
        pd.Timestamp(end, tz="UTC"),
        session="regular",
        price_basis="split_adjusted",
    )
    return q, "yahoo", pd.DatetimeIndex(us_market.schedule(q.start, q.end).market_open)


def _bars(q):
    if q.subject == _BTC:
        starts = pd.date_range(q.start, q.end, freq=q.step, inclusive="left")
        frame = pd.DataFrame({"bar_start": starts, "bar_end": starts + q.step})
        frame = frame.assign(
            source_id="BTCUSDT", currency="USDT", volume_unit="BTC", quote_volume=2
        )
    else:
        sessions = us_market.schedule(q.start, q.end)
        frame = pd.DataFrame({"bar_start": sessions.market_open, "bar_end": sessions.market_close})
        frame = frame.assign(
            source_id="AAPL", currency="USD", volume_unit="shares", quote_volume=None
        )
    return frame.assign(
        session_date=frame.bar_start.dt.strftime("%Y-%m-%d"),
        open=2,
        high=2,
        low=2,
        close=2,
        volume=1,
        is_final=True,
    )


def test_offline_miss_and_invalid_options_leave_no_files(tmp_path, monkeypatch):
    monkeypatch.setattr(filelock, "FileLock", _blocked)
    monkeypatch.setenv("OMNIX_PATH", str(tmp_path))
    window = _btc(1, 3)
    assert inspect_bars_cache(*window, True) == {
        "status": "miss",
        "expected": 2,
        "cached_rows": 0,
        "missing_count": 2,
    }
    with pytest.raises(CacheMiss) as exc:
        load_bars(*window, _blocked, True, False, cache_only=True)
    assert exc.value.code == "cache_miss"
    for cache, refresh in ((None, False), (False, False), (tmp_path, True)):
        with pytest.raises(ValueError, match="cache_only"):
            load_bars(*window, _blocked, cache, refresh, cache_only=True)
    assert not list(tmp_path.iterdir())


def test_read_only_subset_hit_and_interior_miss(tmp_path, monkeypatch):
    original = load_bars(*_btc(0, 3), _bars, tmp_path, False)
    load_bars(*_btc(4, 5), _bars, tmp_path, False)
    monkeypatch.setattr(filelock, "FileLock", _blocked)
    path = next(tmp_path.rglob("*.json"))
    saved = path.stat().st_mtime_ns, path.read_bytes()
    trace = {}
    frame = load_bars(*_btc(1, 2), _blocked, tmp_path, False, cache_only=True, trace=trace)
    pd.testing.assert_frame_equal(frame, original.iloc[1:2].reset_index(drop=True))
    assert trace == {"status": "hit", "reused_rows": 1, "fetched_rows": 0}
    assert inspect_bars_cache(*_btc(1, 5), tmp_path) == {
        "status": "extended",
        "expected": 4,
        "cached_rows": 3,
        "missing_count": 1,
    }
    with pytest.raises(CacheMiss):
        load_bars(*_btc(1, 5), _blocked, tmp_path, False, cache_only=True)
    q, source, expected = _btc(1, 2)
    different = replace(q, subject="BINANCE:PERP:BTC/USDT:USDT")
    with pytest.raises(CacheMiss):
        load_bars(different, source, expected, _blocked, tmp_path, False, cache_only=True)
    assert (path.stat().st_mtime_ns, path.read_bytes()) == saved


def test_offline_corruption_is_not_an_absent_file(tmp_path):
    window = _btc(0, 2)
    load_bars(*window, _bars, tmp_path, False)
    path = next(tmp_path.rglob("*.json"))
    path.write_bytes(b"\xff")
    with pytest.raises(CacheError) as check:
        inspect_bars_cache(*window, tmp_path)
    with pytest.raises(CacheError) as read:
        load_bars(*window, _blocked, tmp_path, False, cache_only=True)
    assert check.value.code == read.value.code == "cache_error"
    assert path.read_bytes() == b"\xff"


@pytest.mark.parametrize(
    "field,value",
    [("trade_count", -1), ("taker_buy_volume", 1.5), ("taker_buy_quote_volume", -0.1)],
)
def test_invalid_trade_activity_is_rejected_before_replay(tmp_path, field, value):
    def candles(q):
        return _bars(q).assign(trade_count=2, taker_buy_volume=0.5, taker_buy_quote_volume=1.0)

    window = _btc(0, 2)
    load_bars(*window, candles, tmp_path, False)
    path = next(tmp_path.rglob("*.json"))
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["records"][0][field] = value
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(CacheError):
        inspect_bars_cache(*window, tmp_path)
    with pytest.raises(CacheError):
        load_bars(*window, _blocked, tmp_path, False, cache_only=True)


def test_only_storage_errors_are_cache_errors(tmp_path, monkeypatch):
    def failed_fetch(q):
        raise OSError("provider unavailable")

    def failed_write(**kwargs):
        raise OSError("disk full")

    window = _btc(1, 2)
    with pytest.raises(OSError, match="provider unavailable"):
        load_bars(*window, failed_fetch, tmp_path, False)
    monkeypatch.setattr("omnifinan.data.storage.NamedTemporaryFile", failed_write)
    with pytest.raises(CacheError, match="disk full"):
        load_bars(*window, _bars, tmp_path, False)
    assert inspect_bars_cache(*window, tmp_path)["status"] == "miss"


def test_binance_counts_holes_separately_from_reused_rows(tmp_path):
    trace = {}
    load_bars(*_btc(1, 2), _bars, tmp_path, False, trace=trace)
    assert trace == {"status": "miss", "reused_rows": 0, "fetched_rows": 1}
    load_bars(*_btc(3, 4), _bars, tmp_path, False)
    calls = []

    def read(q):
        calls.append((q.start.hour, q.end.hour))
        return _bars(q)

    load_bars(*_btc(0, 5), read, tmp_path, False, trace=trace)
    assert calls == [(0, 1), (2, 3), (4, 5)]
    assert trace == {"status": "extended", "reused_rows": 2, "fetched_rows": 3}
    assert inspect_bars_cache(*_btc(2, 4), tmp_path, True) == {
        "status": "refreshed",
        "expected": 2,
        "cached_rows": 2,
        "missing_count": 0,
    }
    load_bars(*_btc(2, 4), read, tmp_path, True, trace=trace)
    assert trace == {"status": "refreshed", "reused_rows": 0, "fetched_rows": 2}
    load_bars(*_btc(2, 4), _blocked, tmp_path, False, trace=trace)
    assert trace == {"status": "hit", "reused_rows": 2, "fetched_rows": 0}
    load_bars(*_btc(2, 4), read, None, False, trace=trace)
    assert trace == {"status": "disabled", "reused_rows": 0, "fetched_rows": 2}


def test_yahoo_counts_full_replacement_even_outside_the_request(tmp_path):
    trace = {}
    load_bars(*_aapl("2024-07-02", "2024-07-04"), _bars, tmp_path, False)
    expanded = _aapl("2024-07-03", "2024-07-06")
    assert inspect_bars_cache(*expanded, tmp_path) == {
        "status": "extended",
        "expected": 2,
        "cached_rows": 1,
        "missing_count": 1,
    }
    frame = load_bars(*expanded, _bars, tmp_path, False, trace=trace)
    assert frame.session_date.tolist() == ["2024-07-03", "2024-07-05"]
    assert trace == {"status": "extended", "reused_rows": 0, "fetched_rows": 3}
    load_bars(*expanded, _bars, tmp_path, True, trace=trace)
    assert trace == {"status": "refreshed", "reused_rows": 0, "fetched_rows": 3}


def test_empty_grids_have_bar_columns_and_never_download(tmp_path):
    trace = {}
    query, source, grid = _btc(1, 2)
    partial = replace(query, end=query.start + pd.Timedelta(minutes=30))
    no_closed_hour = partial, source, grid[grid + partial.step <= partial.end]
    for window in (no_closed_hour, _aapl("2024-07-04", "2024-07-05")):
        assert inspect_bars_cache(*window, tmp_path)["status"] == "no_sessions"
        for cache_only in (True, False):
            frame = load_bars(
                *window, _blocked, tmp_path, False, cache_only=cache_only, trace=trace
            )
            assert frame.empty and {"bar_start", "bar_end", "fetched_at", "close"} <= set(frame)
            assert trace == {"status": "no_sessions", "reused_rows": 0, "fetched_rows": 0}
    assert not list(tmp_path.iterdir())
