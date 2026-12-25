"""Wire contract checks for Binance's public spot and USD-M endpoints."""

from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pandas as pd
import pytest
import requests

from omnifinan import data
from omnifinan.data.contracts import DataError, Query, UnsupportedQuery
from omnifinan.data.providers import binance

START = datetime(2024, 5, 2, tzinfo=UTC)
MS = 1714608000000
DAY = 86400000
SPOT = Query(
    "BINANCE:SPOT:BTC/USDT", START, START + timedelta(days=1), now=START + timedelta(days=2)
)
PERP = replace(SPOT, subject="BINANCE:PERP:BTC/USDT:USDT")


def _candle(t=MS, *, close="59060.61", volume="47583.81961", step=DAY):
    activity = (
        ["0", 0, "0", "0"]
        if volume == "0"
        else ["2778840305.0505786", 1572898, "23240.7537", "1356148775.88"]
    )
    return [t, "58364.97", "59625", "56911.84", close, volume, t + step - 1, *activity, "0"]


@pytest.fixture
def wire(monkeypatch):
    calls = []
    pages = []

    def get(url, *, params, timeout):
        assert timeout > 0
        calls.append((url, params))
        page = pages.pop(0)
        if isinstance(page, requests.RequestException):
            raise page
        response = requests.Response()
        response.status_code = 200
        response.json = lambda: page
        return response

    monkeypatch.setattr(binance.requests, "get", get)
    return calls, pages


def test_spot_and_perpetual_are_separate(wire):
    calls, pages = wire
    pages.extend([[_candle()], [_candle(close="59036.70")]])
    spot = binance.fetch_bars(SPOT).iloc[0]
    perp = binance.fetch_bars(PERP).iloc[0]
    assert spot.close - perp.close == pytest.approx(23.91)
    assert spot.source_id == perp.source_id == "BTCUSDT"
    assert (spot.bar_start, spot.bar_end, spot.session_date) == (START, SPOT.end, "2024-05-02")
    assert spot.is_final and spot.volume_unit == "BTC" and spot.currency == "USDT"
    assert spot.quote_volume == pytest.approx(2778840305.0505786)
    assert (spot.trade_count, spot.taker_buy_volume, spot.taker_buy_quote_volume) == (
        1572898,
        23240.7537,
        1356148775.88,
    )
    args = dict(symbol="BTCUSDT", interval="1d", startTime=MS, endTime=MS + DAY - 1, limit=1000)
    assert calls == [
        ("https://api.binance.com/api/v3/klines", args),
        ("https://fapi.binance.com/fapi/v1/klines", args),
    ]


@pytest.mark.parametrize("basis,selector", [("mark", "symbol"), ("index", "pair")])
def test_nontrade_volume_is_unknown(wire, basis, selector):
    calls, pages = wire
    pages.append([_candle(volume="0")])
    q = replace(PERP, subject="BINANCE:PERP:ETH/USDT:USDT", price_basis=basis)
    row = binance.fetch_bars(q).iloc[0]
    assert calls[0][0].endswith(f"/{basis}PriceKlines")
    assert calls[0][1][selector] == "ETHUSDT"
    assert pd.isna(row.volume) and pd.isna(row.quote_volume)
    assert pd.isna(row.trade_count) and pd.isna(row.taker_buy_volume)
    assert pd.isna(row.taker_buy_quote_volume)


def test_minute_paging_and_exclusion_of_live_bar(wire):
    calls, pages = wire
    q = replace(SPOT, interval="1m", now=START + timedelta(minutes=1001, seconds=10))
    pages.extend(
        [
            [_candle(MS + i * 60000, step=60000) for i in range(1000)],
            [_candle(MS + i * 60000, step=60000) for i in (1000, 1001)],
        ]
    )
    frame = binance.fetch_bars(q)
    assert len(frame) == (q.now - q.start) // timedelta(minutes=1)
    assert frame.bar_end.iloc[-1] == START + timedelta(minutes=1001)
    assert frame.bar_start.is_unique and frame.bar_start.is_monotonic_increasing
    assert calls[1][1]["startTime"] == calls[0][1]["endTime"] + 1 == MS + 60000000


def test_partial_last_bar_excluded_even_if_already_final(wire):
    _, pages = wire
    pages.append([_candle(volume="0"), _candle(MS + DAY)])
    frame = binance.fetch_bars(replace(SPOT, end=SPOT.end + timedelta(hours=1)))
    assert frame.volume.tolist() == [0.0]
    assert frame.trade_count.tolist() == [0]


def test_funding_preserves_event_time_and_signed_decimal(wire):
    calls, pages = wire
    pages.append(
        [
            {"symbol": "BTCUSDT", "fundingTime": MS, "fundingRate": "0.00006634"},
            {
                "symbol": "BTCUSDT",
                "fundingTime": MS + 57600002,
                "fundingRate": "-0.00000123",
                "markPrice": "59229.39228369",
            },
        ]
    )
    frame = binance.fetch_funding(PERP)
    assert frame.settled_at.tolist() == [START, START + timedelta(hours=16, milliseconds=2)]
    assert frame.rate_decimal.tolist() == [0.00006634, -0.00000123]
    assert pd.isna(frame.mark_price.iloc[0])
    assert frame.mark_price.iloc[1] == pytest.approx(59229.39228369)
    assert frame.settlement_currency.tolist() == ["USDT", "USDT"]
    assert calls[0][0].endswith("/fapi/v1/fundingRate")
    assert calls[0][1]["endTime"] == MS + DAY - 1


def test_full_funding_page_advances_one_millisecond(wire):
    calls, pages = wire
    pages.extend(
        [
            [
                {"symbol": "BTCUSDT", "fundingTime": MS + i * 1000, "fundingRate": "0"}
                for i in range(1000)
            ],
            [],
        ]
    )
    frame = binance.fetch_funding(PERP)
    assert len(frame) == calls[0][1]["limit"]
    assert calls[1][1]["startTime"] == MS + 999001


def test_public_funding_rounds_submicrosecond_bounds_up_to_wire_grid(wire):
    calls, pages = wire
    pages.append([dict(symbol="BTCUSDT", fundingTime=MS + 1, fundingRate="0.0001")])
    result = data.funding(
        PERP.subject,
        start="2024-05-02T00:00:00.000000001Z",
        end="2024-05-02T00:00:00.001000001Z",
    )
    assert calls[0][1]["startTime"] == calls[0][1]["endTime"] == MS + 1
    assert result.frame.settled_at.item() == START + timedelta(milliseconds=1)


def test_open_interest_is_timestamped_and_limited(wire):
    calls, pages = wire
    pages.append(
        [
            {
                "symbol": "BTCUSDT",
                "timestamp": MS + 300000,
                "sumOpenInterest": "2.25",
                "sumOpenInterestValue": "133000",
            }
        ]
    )
    row = binance.fetch_open_interest(replace(PERP, interval="5m")).iloc[0]
    assert (row.observed_at, row.quantity, row.unit) == (START + timedelta(minutes=5), 2.25, "BTC")
    assert (row.notional, row.currency) == (133000, "USDT")
    assert calls[0][0].endswith("/futures/data/openInterestHist")
    assert (calls[0][1]["period"], calls[0][1]["limit"]) == ("5m", 500)
    with pytest.raises(UnsupportedQuery, match="month"):
        binance.fetch_open_interest(replace(PERP, now=START + timedelta(days=32)))


@pytest.mark.parametrize(
    "fetch", [binance.fetch_bars, binance.fetch_funding, binance.fetch_open_interest]
)
def test_no_silent_fallback_on_unsupported_requests(wire, fetch):
    calls, _ = wire
    with pytest.raises(UnsupportedQuery):
        fetch(replace(PERP, as_of=PERP.end))
    with pytest.raises(UnsupportedQuery):
        fetch(replace(SPOT, price_basis="mark"))
    assert not calls


@pytest.mark.parametrize(
    "bad_page",
    [
        {"code": -1121, "msg": "Invalid symbol."},
        [_candle(close="nan")],
        [_candle(volume="-1")],
        [_candle(MS + DAY)],
        [_candle(), _candle()],
        [_candle(step=60000)],
        [[MS]],
        requests.HTTPError("429"),
    ],
)
def test_corrupt_bars_and_http_errors_are_not_empty_results(wire, bad_page):
    _, pages = wire
    pages.append(bad_page)
    with pytest.raises(DataError):
        binance.fetch_bars(SPOT)


@pytest.mark.parametrize("field,value", [(8, -1), (8, True), (9, "47584"), (10, "-1")])
def test_corrupt_trade_activity_fails(wire, field, value):
    _, pages = wire
    row = _candle()
    row[field] = value
    pages.append([row])
    with pytest.raises(DataError):
        binance.fetch_bars(PERP)
