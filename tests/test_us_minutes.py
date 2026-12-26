"""Minute OHLCV, session coverage and transport safeguards. No live requests."""

import json
from types import SimpleNamespace

import pandas as pd
import pytest

from omnifinan import data
from omnifinan.data.contracts import Query
from omnifinan.data.providers import us_minutes as minutes
from omnifinan.tasks.spec import check_step

SPY = "US:ETF:SPY"
SHORT = dict(start="2024-11-29", end="2024-12-02", interval="1m")
TIMES = pd.date_range("2024-11-29T14:30Z", periods=210, freq="min")


def yahoo():
    meta = dict(
        symbol="SPY", dataGranularity="1m", currency="USD", exchangeTimezoneName="America/New_York"
    )
    times = [int(t.timestamp()) for t in TIMES] + [int(TIMES[-1].timestamp()) + 60]
    quote = {k: [v] * len(times) for k, v in zip(minutes._FIELDS, [10, 12, 9, 11, 20], strict=True)}
    row = dict(timestamp=times, meta=meta, indicators={"quote": [quote]})
    return dict(chart=dict(result=[row], error=None))


def test_calendar_and_query_rules(monkeypatch):
    monkeypatch.setattr(minutes, "_get", lambda *a: pytest.fail("No network"))
    plan = data.plan_bars(SPY, source="yahoo", start="2024-03-08", end="2024-03-12", interval="1m")
    assert plan["subjects"][SPY]["expected"] == 780
    result = data.bars(SPY, source="alpaca", start="2024-11-28", end="2024-11-29", interval="1m")
    assert result.frame.empty and result.coverage[SPY]["expected"] == 0
    for source, basis in [("yahoo", "dividend_adjusted"), ("alpaca", "split_adjusted")]:
        with pytest.raises(data.UnsupportedQuery):
            data.bars(SPY, source=source, price_basis=basis, **SHORT)
        with pytest.raises(data.UnsupportedQuery):
            data.bars(SPY, source=source, as_of="2024-12-04", **SHORT)


def test_yahoo_validates_each_minute_and_never_caches_gaps(monkeypatch, tmp_path):
    payload = yahoo()
    quote = payload["chart"]["result"][0]["indicators"]["quote"][0]
    quote["volume"][1:5] = [0, None, -10, 0.5]
    quote["high"][5:8] = [8, None, float("inf")]
    monkeypatch.setattr(minutes, "_get", lambda *a: payload)
    with pytest.raises(data.IncompleteData):
        data.bars(SPY, source="yahoo", cache=tmp_path, **SHORT)
    partial = data.bars(SPY, source="yahoo", cache=tmp_path, allow_partial=True, **SHORT)
    info = partial.coverage[SPY]
    assert info["expected"] == 210 and info["missing_count"] == info["rejected_ohlcv"] == 7
    assert info["first_missing"] == TIMES[1].isoformat()
    assert len(partial.frame) == 203 and partial.frame.volume.min() == 20
    with pytest.raises(data.CacheMiss):
        data.bars(SPY, source="yahoo", cache=tmp_path, cache_only=True, **SHORT)


def test_yahoo_cache_and_corrupt_volume(monkeypatch, tmp_path):
    monkeypatch.setattr(minutes, "_get", lambda *a: yahoo())
    frame = data.bars(SPY, source="yahoo", cache=tmp_path, **SHORT).require_complete().frame
    assert frame.bar_start.tolist() == TIMES.tolist()
    assert frame.bar_end.iloc[-1] == pd.Timestamp("2024-11-29T18:00Z")
    cached = data.bars(SPY, source="yahoo", cache=tmp_path, cache_only=True, **SHORT)
    assert cached.coverage[SPY]["cache"]["reused_rows"] == 210
    with pytest.raises(data.CacheMiss):
        data.bars(SPY, source="alpaca", cache=tmp_path, cache_only=True, **SHORT)
    (path,) = tmp_path.rglob("*.json")
    content = json.loads(path.read_text())
    content["records"][0]["volume"] = 0
    path.write_text(json.dumps(content))
    with pytest.raises(data.CacheError, match="volume"):
        data.bars(SPY, source="yahoo", cache=tmp_path, cache_only=True, **SHORT)


def test_wrong_symbol_and_duplicate(monkeypatch):
    payload = yahoo()
    monkeypatch.setattr(minutes, "_get", lambda *a: payload)
    with pytest.raises(data.DataError, match="Unexpected"):
        data.bars("US:ETF:QQQ", source="yahoo", **SHORT)
    times = payload["chart"]["result"][0]["timestamp"]
    times[0] = times[1]
    with pytest.raises(data.DataError, match="duplicate"):
        data.bars(SPY, source="yahoo", **SHORT)


def test_ibkr_snapshot_requires_full_ohlcv_without_inferring_units():
    quote = yahoo()["chart"]["result"][0]["indicators"]["quote"][0]
    times = [t.strftime("%Y-%m-%dT%H:%M:%SZ") for t in TIMES]
    snapshot = dict(
        chart_step=60, source="Last", time=times, **{k: v[:-1] for k, v in quote.items()}
    )
    dates = dict(start=SHORT["start"], end=SHORT["end"])
    step = dict(
        id="ib", call="data.ibkr_minutes", params=dict(instrument=SPY, snapshot=snapshot, **dates)
    )
    check_step(step)
    result = data.ibkr_minutes(SPY, snapshot, **dates).require_complete()
    assert result.frame.bar_start.tolist() == TIMES.tolist()
    assert result.frame.volume_unit.eq("provider_reported").all()
    assert result.meta["identity"] == "caller_supplied"
    with pytest.raises(data.DataError, match="Last"):
        data.ibkr_minutes(SPY, dict(snapshot, source="Midpoint"), **dates)
    snapshot["volume"][-1] = 0
    with pytest.raises(data.IncompleteData, match="17:59"):
        data.ibkr_minutes(SPY, snapshot, **dates)
    snapshot["volume"].pop()
    with pytest.raises(data.DataError, match="misaligned"):
        data.ibkr_minutes(SPY, snapshot, **dates)
    del snapshot["volume"]
    with pytest.raises(ValueError, match="volume"):
        check_step(step)


def test_in_progress_minute_and_recent_sip_are_excluded(monkeypatch):
    q = Query(
        SPY,
        pd.Timestamp(SHORT["start"], tz="UTC"),
        pd.Timestamp(SHORT["end"], tz="UTC"),
        interval="1m",
        session="regular",
        now=TIMES[2] + pd.Timedelta(seconds=30),
    )
    assert minutes.grid(q).tolist() == TIMES[:2].tolist()
    monkeypatch.setenv("APCA_API_KEY_ID", "test-id")
    monkeypatch.setenv("APCA_API_SECRET_KEY", "test-key")
    monkeypatch.setattr(minutes, "_get", lambda *a: pytest.fail("No network"))
    with pytest.raises(data.UnsupportedQuery, match="15 minutes"):
        minutes.fetch_sip(q)


def test_free_sip_only_with_auth_and_pagination(monkeypatch):
    monkeypatch.setenv("APCA_API_KEY_ID", "test-id")
    monkeypatch.delenv("APCA_API_SECRET_KEY", raising=False)
    records = [dict(t=t.strftime("%Y-%m-%dT%H:%M:%SZ"), o=10, h=12, l=9, c=11, v=32) for t in TIMES]
    tokens = []

    def request(feed, url, params, headers):
        assert feed == "alpaca" and url.endswith("/SPY/bars")
        assert headers == {"APCA-API-KEY-ID": "test-id", "APCA-API-SECRET-KEY": "test-secret"}
        assert params["feed"] == "sip" and params["adjustment"] == "raw"
        assert params["timeframe"] == "1Min" and params["end"] == TIMES[-1].isoformat()
        tokens.append(params.get("page_token"))
        if len(tokens) == 1:
            return dict(symbol="SPY", bars=records[:50], next_page_token="second")
        return dict(symbol="SPY", bars=records[50:], next_page_token=None)

    monkeypatch.setattr(minutes, "_get", request)
    with pytest.raises(data.MissingConfiguration):
        data.bars(SPY, source="alpaca", **SHORT)
    monkeypatch.setenv("APCA_API_SECRET_KEY", "test-secret")
    result = data.bars(SPY, source="alpaca", **SHORT).require_complete()
    assert tokens == [None, "second"]
    assert result.frame.volume.sum() == 210 * 32 and result.frame.price_basis.eq("raw").all()
    assert "test-secret" not in str(result.meta)


def test_rate_limit_pauses_feed_without_retry(monkeypatch):
    calls, sleeps = [], []
    monkeypatch.setattr(minutes, "_BLOCKED", {})
    monkeypatch.setattr(minutes, "_NEXT", {"yahoo": 121})
    monkeypatch.setattr(minutes.time, "monotonic", lambda: 61)
    monkeypatch.setattr(minutes.time, "sleep", sleeps.append)

    def blocked(*a, **kw):
        calls.append(kw)
        return SimpleNamespace(status_code=429, headers={})

    monkeypatch.setattr("curl_cffi.requests.get", blocked)
    with pytest.raises(data.DataError, match="429"):
        data.bars(SPY, source="yahoo", **SHORT)
    with pytest.raises(data.DataError, match="paused"):
        data.bars(SPY, source="yahoo", **SHORT)
    assert len(calls) == 1 and sleeps == [60]
