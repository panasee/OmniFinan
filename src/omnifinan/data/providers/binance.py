"""Binance public REST data. Times on the wire are milliseconds since the UTC epoch."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from math import isfinite

import pandas as pd
import requests

from ..contracts import DataError, Query, UnsupportedQuery

BAR_INTERVALS = ("1m", "3m", "5m", "15m", "30m", "1h", "2h", "4h", "6h", "8h", "12h", "1d")
OI_INTERVALS = ("5m", "15m", "30m", "1h", "2h", "4h", "6h", "12h", "1d")

_SPOT = "https://api.binance.com"
_FUTURES = "https://fapi.binance.com"
_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
_MS = timedelta(milliseconds=1)
_KLINE_FIELDS = 12


def _market(q: Query, *, perpetual_only: bool = False) -> tuple[str, str, bool]:
    if q.as_of is not None or q.as_of_date is not None:
        raise UnsupportedQuery("Binance REST does not expose point-in-time publication history")
    venue, product, pair = q.subject.split(":", 2)
    base, quote = pair.split("/")
    perpetual = product == "PERP"
    if venue != "BINANCE" or (perpetual_only and not perpetual):
        raise UnsupportedQuery(f"Expected Binance perpetual contract, got {q.subject}")
    if (product, quote) not in {("SPOT", "USDT"), ("PERP", "USDT:USDT")}:
        raise UnsupportedQuery(f"Unsupported Binance instrument: {q.subject}")
    return base + "USDT", base, perpetual


def _ceil_ms(dt: datetime) -> int:
    # Both exclusive upper bounds and inclusive lower bounds round up to the wire grid.
    return -((_EPOCH - dt) // _MS)


def _interval_ms(interval: str) -> int:
    return int(interval[:-1]) * {"m": 60_000, "h": 3_600_000, "d": 86_400_000}[interval[-1]]


def _number(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise DataError(f"Expected numeric Binance value, got {value!r}")
    try:
        result = float(value)
    except ValueError as exc:
        raise DataError(f"Invalid Binance number {value!r}") from exc
    if not isfinite(result):
        raise DataError(f"Non-finite Binance number {value!r}")
    return result


def _rows(q: Query, url: str, params: dict, time_key: int | str, step_ms: int | None):
    """Page [start, end). Keep fixed-cadence windows within the endpoint's row limit."""
    limit = params["limit"]
    start = _ceil_ms(q.start)
    end = min(_ceil_ms(q.end), (q.now - _EPOCH) // _MS + 1)
    while start < end:
        stop = min(start + limit * step_ms, end) if step_ms else end
        page = {**params, "startTime": start, "endTime": stop - 1}
        try:
            response = requests.get(url, params=page, timeout=20)
            response.raise_for_status()
            payload = response.json()
        except requests.RequestException as exc:
            raise DataError(f"Binance request failed for {q.subject} at {url}: {exc}") from exc
        if not isinstance(payload, list) or len(payload) > limit:
            raise DataError(f"Unexpected Binance response from {url}: {str(payload)[:200]}")

        previous = start - 1
        for row in payload:
            if time_key == 0:
                if not isinstance(row, list) or len(row) != _KLINE_FIELDS:
                    raise DataError("Invalid Binance kline, expected 12 fields")
            elif not isinstance(row, dict) or row.get("symbol") != params["symbol"]:
                raise DataError(f"Expected Binance entry for {params['symbol']}")
            elif time_key not in row:
                raise DataError(f"Missing Binance timestamp {time_key}")
            timestamp = row[time_key]
            if not isinstance(timestamp, int) or not previous < timestamp < stop:
                raise DataError(f"Unordered or out-of-range Binance timestamp {timestamp!r}")
            yield row
            previous = timestamp

        # Funding events follow the reported settlement timestamps, not a fixed schedule.
        start = previous + 1 if step_ms is None and len(payload) == limit else stop


def fetch_bars(q: Query) -> pd.DataFrame:
    """Read closed spot or USD-M candles, preserving reported base and quote volumes."""
    symbol, base, perpetual = _market(q)
    if q.interval not in BAR_INTERVALS or q.session != "24x7":
        raise UnsupportedQuery(f"Unsupported Binance interval/session {q.interval}/{q.session}")
    if q.price_basis == "trade":
        url = _FUTURES + "/fapi/v1/klines" if perpetual else _SPOT + "/api/v3/klines"
    elif perpetual and q.price_basis in {"mark", "index"}:
        url = _FUTURES + f"/fapi/v1/{q.price_basis}PriceKlines"
    else:
        raise UnsupportedQuery(f"Unsupported price basis {q.price_basis} for {q.subject}")
    selector = "pair" if q.price_basis == "index" else "symbol"
    params = {selector: symbol, "interval": q.interval, "limit": 1000}
    step = _interval_ms(q.interval)
    records = []
    for row in _rows(q, url, params, 0, step_ms=step):
        if row[0] % step or row[6] != row[0] + step - 1:
            raise DataError(f"Binance candle boundaries do not match {q.interval}")
        start = _EPOCH + row[0] * _MS
        end = _EPOCH + (row[6] + 1) * _MS
        if end > q.now or end > q.end:
            continue
        opening, high, low, close = map(_number, row[1:5])
        if not (0 < low <= min(opening, close) <= max(opening, close) <= high):
            raise DataError(f"Invalid Binance OHLC for {symbol} at {start}")
        # In the mark/index schema the volume slots are ignored placeholders.
        volume = quote_volume = trade_count = taker_buy_volume = taker_buy_quote_volume = None
        if q.price_basis == "trade":
            volume, quote_volume = _number(row[5]), _number(row[7])
            trade_count = row[8]
            taker_buy_volume, taker_buy_quote_volume = _number(row[9]), _number(row[10])
            if type(trade_count) is not int or trade_count < 0:
                raise DataError(f"Invalid Binance trade count for {symbol} at {start}")
            if not (
                0 <= taker_buy_volume <= volume and 0 <= taker_buy_quote_volume <= quote_volume
            ):
                raise DataError(f"Inconsistent Binance volume for {symbol} at {start}")
        records.append(
            (
                symbol,
                start,
                end,
                start.date().isoformat(),
                opening,
                high,
                low,
                close,
                volume,
                base if volume is not None else None,
                quote_volume,
                trade_count,
                taker_buy_volume,
                taker_buy_quote_volume,
                "USDT",
                True,
            )
        )
    return pd.DataFrame.from_records(
        records,
        columns=[
            "source_id",
            "bar_start",
            "bar_end",
            "session_date",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "volume_unit",
            "quote_volume",
            "trade_count",
            "taker_buy_volume",
            "taker_buy_quote_volume",
            "currency",
            "is_final",
        ],
    )


def fetch_funding(q: Query) -> pd.DataFrame:
    """Return actual USD-M settlements. Older rows may lack an associated mark price."""
    symbol, _, _ = _market(q, perpetual_only=True)
    records = []
    url = _FUTURES + "/fapi/v1/fundingRate"
    params = {"symbol": symbol, "limit": 1000}
    for row in _rows(q, url, params, "fundingTime", step_ms=None):
        settled = _EPOCH + row["fundingTime"] * _MS
        rate = _number(row.get("fundingRate"))
        mark = row.get("markPrice")
        price = None if mark in (None, "") else _number(mark)
        records.append((symbol, settled, rate, price, "USDT"))
    return pd.DataFrame.from_records(
        records,
        columns=[
            "source_id",
            "settled_at",
            "rate_decimal",
            "mark_price",
            "settlement_currency",
        ],
    )


def fetch_open_interest(q: Query) -> pd.DataFrame:
    """Read recent USD-M open interest, quoted in base asset and USDT."""
    symbol, base, _ = _market(q, perpetual_only=True)
    if q.interval not in OI_INTERVALS:
        raise UnsupportedQuery(f"Unsupported Binance open interest period {q.interval}")
    if q.start < q.now - pd.DateOffset(months=1):
        raise UnsupportedQuery("Binance openInterestHist only covers the latest month")
    params = {"symbol": symbol, "period": q.interval, "limit": 500}
    records = []
    url = _FUTURES + "/futures/data/openInterestHist"
    for row in _rows(q, url, params, "timestamp", step_ms=_interval_ms(q.interval)):
        observed = _EPOCH + row["timestamp"] * _MS
        quantity = _number(row.get("sumOpenInterest"))
        notional = _number(row.get("sumOpenInterestValue"))
        if quantity < 0 or notional < 0:
            raise DataError(f"Negative Binance open interest for {symbol} at {observed}")
        records.append((symbol, observed, quantity, base, notional, "USDT"))
    return pd.DataFrame.from_records(
        records,
        columns=[
            "source_id",
            "observed_at",
            "quantity",
            "unit",
            "notional",
            "currency",
        ],
    )
