"""Public queries, real session calendar and file-cache regression tests."""

import json
import os
import subprocess
import sys
from datetime import UTC, datetime

import pandas as pd
import pytest

from omnifinan import data
from omnifinan.data import queries
from omnifinan.data.providers import fred, us_market

SPOT = "BINANCE:SPOT:BTC/USDT"
PERP = "BINANCE:PERP:BTC/USDT:USDT"
DAY = {"start": "2024-05-02", "end": "2024-05-03"}
US = "US:STOCK:AAPL"


def test_import_without_runtime_or_agent(tmp_path):
    env = dict(os.environ, OMNIX_PATH=str(tmp_path))
    subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            """
import sys
from omnifinan import catalog, data, research, tasks
assert data.capabilities("binance", "bars")
assert catalog.describe("data.bars")["sources"]
assert tasks.schema("data.bars")["properties"]["call"] == {"const": "data.bars"}
for name in [
    "langgraph", "langchain", "pyomnix", "moomoo", "yfinance", "akshare", "pypdf",
    "talib", "plotly", "omnifinan.unified_api", "omnifinan.data.unified_service",
    "omnifinan.legacy",
]:
    assert name not in sys.modules, name
""",
        ],
        env=env,
        check=True,
    )
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "symbol",
    ["BTC", "AAPL", "BINANCE:SPOT:BTC/USD", "BINANCE:PERP:BTC/USDT", "BINANCE:SPOT:BTC/USDT:USDT"],
)
def test_no_implicit_asset_conversion(symbol):
    with pytest.raises(data.UnsupportedQuery):
        data.resolve(symbol)


def test_qualified_identifiers():
    assert data.resolve("binance:spot:btcusdt") == SPOT
    assert data.resolve("binance:perp:btc-usdt:usdt") == PERP
    assert data.resolve("us:stock:brk-b") == "US:STOCK:BRK-B"


def test_reject_naive_clock_and_reversed_windows():
    with pytest.raises(ValueError, match="timezone"):
        data.bars(SPOT, source="binance", start="2024-03-01T01:00", end="2024-03-02")
    with pytest.raises(ValueError, match="precede"):
        data.filings("320193", start="2024-05-05", end="2024-05-02")


def test_intraday_cache_gaps_and_separation(monkeypatch, tmp_path):
    calls = []

    def read(q):
        calls.append((q.subject, q.start.hour, q.end.hour, q.price_basis))
        idx = pd.date_range(q.start, q.end, freq="1h", inclusive="left")
        return pd.DataFrame(
            {
                "source_id": "BTCUSDT",
                "currency": "USDT",
                "volume": 1.0 if q.price_basis == "trade" else None,
                "volume_unit": "BTC" if q.price_basis == "trade" else None,
                "quote_volume": 59000.0 if q.price_basis == "trade" else None,
                "bar_start": idx,
                "bar_end": idx + pd.Timedelta(hours=1),
                "session_date": "2024-05-02",
                "is_final": True,
                "open": 59000.0,
                "low": 58000.0,
                "high": 60000.0,
                "close": 59060.61 if q.subject == SPOT else 59036.70,
            }
        )

    monkeypatch.setitem(queries._READERS, ("binance", "bars"), read)

    def query(start, end, name=SPOT, **options):
        return data.bars(
            name,
            source="binance",
            cache=tmp_path,
            interval="1h",
            start=datetime(2024, 5, 2, start, tzinfo=UTC),
            end=datetime(2024, 5, 2, end, tzinfo=UTC),
            **options,
        )

    query(10, 12)
    query(14, 15)
    frame = query(10, 16).require_complete().frame
    assert [call[1:3] for call in calls] == [(10, 12), (14, 15), (12, 14), (15, 16)]
    assert len(frame) == 6
    pd.testing.assert_frame_equal(frame, query(10, 16, "BINANCE:SPOT:BTCUSDT").frame)
    assert len(calls) == 4
    assert query(10, 16, PERP).frame.close.iloc[0] == 59036.70
    query(10, 16, PERP, price_basis="mark")
    assert len(calls) == 6
    with pytest.raises(data.UnsupportedQuery):
        query(10, 16, as_of="2024-05-04")
    assert len(calls) == 6
    query(10, 16, refresh=True)
    assert len(calls) == 7


def test_corrupt_cache_is_not_a_miss(monkeypatch, tmp_path):
    path = tmp_path / "datasets" / "bars_v2"
    path.mkdir(parents=True)
    calls = []

    def read(q):
        calls.append(q)
        return pd.DataFrame(
            [
                dict(
                    bar_start=q.start,
                    bar_end=q.end,
                    source_id="BTCUSDT",
                    currency="USDT",
                    volume=1.0,
                    volume_unit="BTC",
                    quote_volume=1.0,
                    open=1.0,
                    high=1.0,
                    low=1.0,
                    close=1.0,
                    is_final=True,
                    session_date=q.start.date().isoformat(),
                )
            ]
        )

    monkeypatch.setitem(queries._READERS, ("binance", "bars"), read)
    data.bars(SPOT, source="binance", cache=tmp_path, **DAY)
    file = next(path.glob("*.json"))
    payload = json.loads(file.read_text(encoding="utf-8"))
    for field, invalid in (
        ("is_final", False),
        ("bar_start", "2024-05-02T00:00:00"),
        ("bar_end", "2024-05-03T00:00:00"),
        ("fetched_at", "2024-05-04T00:00:00"),
        ("bar_end", "2035-05-03T00:00:00Z"),
        ("close", None),
        ("close", True),
        ("currency", "USD"),
        ("volume", -1),
        ("volume_unit", "ETH"),
        ("quote_volume", None),
        ("high", 0.9),
        ("source_id", "ETHUSDT"),
    ):
        original = payload["records"][0][field]
        payload["records"][0][field] = invalid
        file.write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(data.CacheError):
            data.bars(SPOT, source="binance", cache=tmp_path, **DAY)
        payload["records"][0][field] = original
    file.write_text("{bad", encoding="utf-8")
    with pytest.raises(data.CacheError):
        data.bars(SPOT, source="binance", cache=tmp_path, **DAY)
    assert len(calls) == 1


def test_future_data_is_not_a_successful_empty_result():
    future = dict(start="2099-01-01", end="2099-01-02")
    with pytest.raises(ValueError, match="future"):
        data.bars(SPOT, source="binance", **future)
    with pytest.raises(ValueError, match="future"):
        data.funding(PERP, **future)


def _history(symbol, q):
    if symbol == "FAIL":
        raise data.DataError("source failure")
    return pd.DataFrame(
        {
            "Open": [100, 25],
            "High": [102, 26],
            "Low": [99, 24],
            "Close": [100, 25],
            "Adj Close": [90, 25],
            "Volume": [100, 400],
            "Dividends": [0.5, 0],
            "Stock Splits": [0, 4],
        },
        index=pd.DatetimeIndex(["2024-07-03", "2024-07-05"], tz="America/New_York"),
    )


def test_us_half_day_actions_and_adjustment(monkeypatch, tmp_path):
    monkeypatch.setattr(us_market, "_history", _history)
    window = dict(start="2024-07-03", end="2024-07-06")
    daily = data.bars(US, source="yahoo", **window, cache=tmp_path)
    assert daily.coverage[US]["expected"] == 2
    assert daily.frame.bar_end.dt.hour.tolist() == [17, 20]
    assert daily.frame.quote_volume.isna().all()
    adjusted = data.bars(
        US, source="yahoo", **window, cache=tmp_path, price_basis="dividend_adjusted"
    )
    assert adjusted.frame.close.tolist() == [90, 25]
    assert adjusted.frame.volume.tolist() == [100, 400]
    assert data.bars(US, source="yahoo", **window, cache=tmp_path).frame.close.tolist() == [100, 25]
    actions = data.actions(US, **window)
    assert actions.frame.action.tolist() == ["dividend", "split"]
    assert actions.frame.value.tolist() == [0.5, 4.0]
    assert data.bars(US, source="yahoo", start="2024-07-04", end="2024-07-05").frame.empty


def test_strict_and_partial_are_explicit(monkeypatch):
    monkeypatch.setattr(us_market, "_history", _history)
    window = dict(start="2024-07-03", end="2024-07-06", source="yahoo")
    with pytest.raises(data.DataError, match="source failure"):
        data.bars([US, "US:STOCK:FAIL"], **window)
    result = data.bars([US, "US:STOCK:FAIL"], allow_partial=True, **window)
    assert result.issues[0]["subject"] == "US:STOCK:FAIL"
    assert set(result.frame.instrument_id) == {US}
    with pytest.raises(data.IncompleteData):
        result.require_complete()
    with pytest.raises(data.IncompleteData):
        data.bars("US:STOCK:FAIL", allow_partial=True, **window)
    monkeypatch.setattr(us_market, "_history", lambda *a: _history(*a).iloc[:1])
    with pytest.raises(data.IncompleteData):
        data.bars(US, **window)


@pytest.mark.parametrize("field,bad", [("Volume", "missing"), ("Close", True), ("Low", None)])
def test_malformed_prices_are_typed_source_failures(monkeypatch, field, bad):
    def history(symbol, q):
        frame = _history(symbol, q)
        if symbol == "BAD":
            frame[field] = bad
        return frame

    monkeypatch.setattr(us_market, "_history", history)
    window = dict(start="2024-07-03", end="2024-07-06", source="yahoo")
    names = [US, "US:STOCK:BAD"]
    with pytest.raises(data.DataError, match=field):
        data.bars(names, **window)
    result = data.bars(names, allow_partial=True, **window)
    assert set(result.frame.instrument_id) == {US}
    assert result.issues[0]["code"] == "source_error"
    assert result.issues[0]["subject"] == names[1]
    with pytest.raises(data.IncompleteData):
        result.require_complete()


@pytest.mark.parametrize("bad", [True, "bad", pd.NA])
def test_invalid_actions_are_typed_failures_in_partial_batches(monkeypatch, bad):
    def history(symbol, q):
        frame = _history(symbol, q)
        if symbol == "BAD":
            frame["Dividends"] = bad
        return frame

    monkeypatch.setattr(us_market, "_history", history)
    names = [US, "US:STOCK:BAD"]
    window = dict(start="2024-07-03", end="2024-07-06")
    with pytest.raises(data.DataError, match="Dividends"):
        data.actions(names, **window)
    result = data.actions(names, allow_partial=True, **window)
    assert result.frame.instrument_id.tolist() == [US, US]
    assert result.issues[0]["subject"] == names[1]
    assert result.issues[0]["code"] == "source_error"


def test_keyless_fred_never_answers_a_vintage_query(monkeypatch):
    class Response:
        text = "observation_date,GDP\n2024-01-01,2.0\n"

        def raise_for_status(self):
            pass

    def get(url, params, timeout):
        assert params == {"id": "GDP", "cosd": "2024-01-01", "coed": "2024-03-31"}
        return Response()

    monkeypatch.setattr(fred.requests, "get", get)
    kwargs = dict(source="fred_csv", start="2024-01-01", end="2024-04-01")
    row = data.macro("FRED:GDP", **kwargs).frame.iloc[0]
    assert row["value"] == 2.0 and pd.isna(row["vintage_date"])
    with pytest.raises(data.UnsupportedQuery):
        data.macro("FRED:GDP", as_of="2024-05-30", **kwargs)
    with pytest.raises(data.UnsupportedQuery):
        data.macro("FRED:GDP", versions="all", **kwargs)
    Response.text = "observation_date,GDP\n2024-01-01,.\n"
    with pytest.raises(data.IncompleteData):
        data.macro("FRED:GDP", **kwargs)
    Response.text = "observation_date,GDP\n2024-01-01,0\n"
    assert data.macro("FRED:GDP", **kwargs).frame.value.item() == 0
