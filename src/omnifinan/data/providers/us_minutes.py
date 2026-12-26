"""US minute bars and SIP trades. Never repair missing trades or combine feeds."""

import os
import time
from http import HTTPStatus
from threading import Lock

import numpy as np
import pandas as pd

from ..contracts import DataError, MissingConfiguration, Query, UnsupportedQuery
from .us_market import schedule

_FIELDS = ["open", "high", "low", "close", "volume"]
_LOCKS = {feed: Lock() for feed in ("yahoo", "alpaca")}
_NEXT = {}
_BLOCKED = {}


def session_bounds(start, end, session):
    sessions = schedule(start, end)
    if session == "regular" or sessions.empty:
        return sessions
    local = sessions.index.tz_localize("America/New_York")
    if session == "pre":
        return sessions.assign(
            market_open=(local + pd.Timedelta(hours=4)).tz_convert("UTC"),
            market_close=sessions.market_open,
        )
    if session == "post":
        return sessions.assign(
            market_open=sessions.market_close,
            market_close=(local + pd.Timedelta(hours=20)).tz_convert("UTC"),
        )
    raise UnsupportedQuery("Unknown US session")


def grid(q: Query) -> pd.DatetimeIndex:
    sessions = session_bounds(q.start, q.end, q.session)
    minutes = [
        pd.date_range(row.market_open, row.market_close, freq="min", inclusive="left")
        for row in sessions.itertuples()
    ]
    if not minutes:
        return pd.DatetimeIndex([], tz="UTC")
    starts = minutes[0].append(minutes[1:])
    return starts[starts + q.step <= q.now]


def _get(feed, url, params, headers=None):
    """Pace actual network calls per feed across threads. No retries or redirects."""
    from curl_cffi import requests

    with _LOCKS[feed]:
        now = time.monotonic()
        if _BLOCKED.get(feed, 0) > now:
            raise DataError(f"{feed} minute feed paused after access refusal")
        delay = _NEXT.get(feed, 0) - now
        if delay > 0:
            time.sleep(delay)
        _NEXT[feed] = time.monotonic() + 60
        try:
            response = requests.get(
                url, params=params, headers=headers, timeout=20, allow_redirects=False
            )
        except requests.RequestsError as exc:
            raise DataError(f"{feed} minute request failed: {type(exc).__name__}") from None
        if response.status_code in {401, 403, 429}:
            wait = response.headers.get("Retry-After", "")
            _BLOCKED[feed] = time.monotonic() + max(900, int(wait) if wait.isdecimal() else 0)
        if response.status_code != HTTPStatus.OK:
            raise DataError(f"{feed} minute HTTP {response.status_code}")
    try:
        payload = response.json()
    except ValueError as exc:
        raise DataError(f"Invalid {feed} minute JSON") from exc
    if not isinstance(payload, dict):
        raise DataError(f"Invalid {feed} minute response")
    return payload


def _normalize(raw, ticker, expected, *, volume_unit="shares"):
    times = raw.index
    if times.hasnans or times.has_duplicates or not times.equals(times.floor("min")):
        raise DataError(f"Invalid or duplicate minute timestamps for {ticker}")
    # SIP can include extended trading. Yahoo can include a closing snapshot.
    rows = raw.loc[times.isin(expected), _FIELDS].sort_index()
    if any(rows[k].notna().any() and rows[k].dtype.kind not in "iuf" for k in _FIELDS):
        raise DataError(f"Non-numeric minute OHLCV for {ticker}")
    rows = rows.astype(float)
    prices = rows[_FIELDS[:4]]
    valid = (
        np.isfinite(rows).all(axis=1)
        & rows.gt(0).all(axis=1)
        & rows.volume.mod(1).eq(0)
        & rows.high.eq(prices.max(axis=1))
        & rows.low.eq(prices.min(axis=1))
    )
    result = rows[valid].copy()
    result["volume"] = result.volume.astype("int64")
    result.insert(0, "bar_end", result.index + pd.Timedelta(minutes=1))
    result.insert(0, "bar_start", result.index)
    result.insert(
        0, "session_date", result.index.tz_convert("America/New_York").strftime("%Y-%m-%d")
    )
    result.insert(0, "source_id", ticker)
    result = result.reset_index(drop=True).assign(
        volume_unit=volume_unit, currency="USD", quote_volume=None, is_final=True
    )
    result.attrs["rejected_ohlcv"] = int((~valid).sum())
    return result


def read_ibkr(snapshot: dict, ticker: str, expected: pd.DatetimeIndex) -> pd.DataFrame:
    """Read an external IBKR price-history response. No account or network access."""
    if (
        snapshot.get("chart_step") != 60
        or snapshot.get("source") != "Last"
        or snapshot.get("error")
    ):
        raise DataError("Expected a successful IBKR Last history with chart_step=60")
    times = snapshot.get("time")
    if not isinstance(times, list) or not all(
        isinstance(t, str) and t.endswith("Z") for t in times
    ):
        raise DataError("Expected IBKR UTC timestamps")
    if any(
        not isinstance(snapshot.get(k), list) or len(snapshot[k]) != len(times) for k in _FIELDS
    ):
        raise DataError("Missing or misaligned IBKR OHLCV arrays")
    try:
        index = pd.to_datetime(times, utc=True, format="ISO8601")
    except (ValueError, OverflowError) as exc:
        raise DataError("Invalid IBKR timestamps") from exc
    raw = pd.DataFrame({k: snapshot[k] for k in _FIELDS}, index=index)
    # The connector supplies no volume-unit field. Do not rescale or infer lots.
    return _normalize(raw, ticker, expected, volume_unit="provider_reported")


def fetch_yahoo(q: Query) -> pd.DataFrame:
    """Use unfilled chart arrays, before any substitution of zero for unknown volume."""
    ticker = q.subject.split(":")[-1]
    expected = grid(q)
    params = {
        "period1": int(expected[0].timestamp()),
        "period2": int((expected[-1] + q.step).timestamp()),
        "interval": "1m",
        "includePrePost": "false",
    }
    body = _get("yahoo", f"https://query2.finance.yahoo.com/v8/finance/chart/{ticker}", params)
    try:
        chart = body["chart"]
        if chart["error"] or len(chart["result"]) != 1:
            raise DataError(f"Yahoo minute history unavailable for {ticker}")
        row = chart["result"][0]
        meta = row["meta"]
        if (
            meta["symbol"] != ticker
            or meta["currency"] != "USD"
            or meta["dataGranularity"] != "1m"
            or meta["exchangeTimezoneName"] != "America/New_York"
        ):
            raise DataError(f"Unexpected Yahoo minute series for {ticker}")
        times = pd.to_datetime(row["timestamp"], unit="s", utc=True)
        quotes = row["indicators"]["quote"][0]
        if any(not isinstance(quotes[k], list) or len(quotes[k]) != len(times) for k in _FIELDS):
            raise DataError(f"Misaligned Yahoo minute arrays for {ticker}")
        raw = pd.DataFrame({k: quotes[k] for k in _FIELDS}, index=times)
    except (IndexError, KeyError, TypeError, ValueError, OverflowError) as exc:
        raise DataError(f"Malformed Yahoo minute history for {ticker}") from exc
    return _normalize(raw, ticker, expected)


def _headers():
    headers = {}
    for header in ("APCA-API-KEY-ID", "APCA-API-SECRET-KEY"):
        key = header.replace("-", "_")
        if not (value := os.getenv(key, "").strip()):
            raise MissingConfiguration(f"Set {key} for Alpaca historical SIP")
        headers[header] = value
    return headers


def _pages(url, params):
    headers = _headers()
    seen = set()
    while True:
        body = _get("alpaca", url, params.copy(), headers)
        yield body
        token = body.get("next_page_token")
        if token is None:
            return
        if not isinstance(token, str) or not token or token in seen:
            raise DataError("Invalid Alpaca pagination")
        seen.add(token)
        params["page_token"] = token


def _sip_records(tickers, expected, now):
    if expected[-1] > now - pd.Timedelta(minutes=15):
        raise UnsupportedQuery("Alpaca free SIP requires an end at least 15 minutes old")
    params = dict(
        timeframe="1Min",
        feed="sip",
        adjustment="raw",
        asof="-",
        sort="asc",
        limit=10000,
        start=expected[0].isoformat(),
        end=expected[-1].isoformat(),
    )
    records = {symbol: [] for symbol in tickers}
    url = "https://data.alpaca.markets/v2/stocks"
    if len(records) == 1:
        url += "/" + tickers[0]
    else:
        params["symbols"] = ",".join(records)
    for body in _pages(url + "/bars", params):
        page = body.get("bars")
        if len(records) == 1:
            if body.get("symbol") != tickers[0]:
                raise DataError("Unexpected Alpaca minute symbol")
            page = {tickers[0]: page}
        if not isinstance(page, dict) or not page.keys() <= records.keys():
            raise DataError("Unexpected Alpaca minute series")
        for symbol, rows in page.items():
            if not isinstance(rows, list):
                raise DataError("Malformed Alpaca bars")
            records[symbol].extend(rows)
        if body.get("next_page_token") and not any(page.values()):
            raise DataError("Empty Alpaca page with continuation")
    return records


def _sip_frame(records, ticker, expected):
    try:
        if any(not isinstance(row["t"], str) or not row["t"].endswith("Z") for row in records):
            raise DataError("Expected UTC Alpaca minute timestamps")
        times = pd.to_datetime([row["t"] for row in records], utc=True, format="ISO8601")
        raw = pd.DataFrame(
            [[row[k] for k in "ohlcv"] for row in records], columns=_FIELDS, index=times
        )
    except (TypeError, KeyError, ValueError, OverflowError) as exc:
        raise DataError(f"Malformed Alpaca minute history for {ticker}") from exc
    return _normalize(raw, ticker, expected)


def fetch_sip(q: Query) -> pd.DataFrame:
    """Historical SIP only. Never substitute the narrower IEX feed."""
    expected = grid(q)
    ticker = q.subject.split(":")[-1]
    return _sip_frame(_sip_records([ticker], expected, q.now)[ticker], ticker, expected)


def batch_reader(windows, expected, now):
    """Share one paginated response per identical missing window across workers."""
    groups = {}
    spans = {}
    for name, window in windows.items():
        # Split around cached minutes, not nights, weekends or holidays.
        positions = expected.get_indexer(window)
        spans[name] = []
        for part in np.split(positions, np.flatnonzero(np.diff(positions) > 1) + 1):
            if len(part):
                span = expected[part[0]], expected[part[-1]]
                groups.setdefault(span, []).append(name.split(":")[-1])
                spans[name].append(span)
    lock = Lock()
    results = {}

    def get_span(span):
        with lock:
            if span not in results:
                try:
                    results[span] = _sip_records(groups[span], span, now)
                except DataError as exc:
                    # Propagate the same failed request to each affected instrument, once.
                    results[span] = exc
            result = results[span]
        if isinstance(result, DataError):
            raise type(result)(str(result)) from result
        return result

    def read(q):
        ticker = q.subject.split(":")[-1]
        rows = []
        for span in spans[q.subject]:
            rows.extend(get_span(span)[ticker])
        return _sip_frame(rows, ticker, windows[q.subject])

    return read


# Selected US equity conditions. Preserve unrecognized codes for inspection.
_CONDITIONS = {
    "7": "qualified_contingent",
    "V": "contingent",
    "I": "odd_lot",
    "4": "derivatively_priced",
    "F": "intermarket_sweep",
    "P": "prior_reference",
    "O": "opening",
    "6": "closing",
    "Q": "official_open",
    "M": "official_close",
    "T": "extended_hours",
    "U": "extended_hours",
    "X": "cross",
}


def _labels(codes, tape):
    labels = []
    for code in codes:
        if code in {"@", " "}:
            continue
        if (code == "B" and tape in {"A", "B"}) or (code == "W" and tape == "C"):
            labels.append("average_price")
        else:
            labels.append(_CONDITIONS.get(code, "other"))
    return "|".join(dict.fromkeys(labels)) or "regular"


def fetch_trades(q: Query) -> pd.DataFrame:
    ticker = q.subject.split(":")[-1]
    if q.end > q.now - pd.Timedelta(minutes=15):
        raise UnsupportedQuery("Alpaca free SIP requires an end at least 15 minutes old")
    params = dict(
        start=q.start.isoformat(),
        end=(pd.Timestamp(q.end) - pd.Timedelta(1, unit="ns")).isoformat(),
        feed="sip",
        asof="-",
        sort="asc",
        limit=10000,
    )
    url = f"https://data.alpaca.markets/v2/stocks/{ticker}/trades"
    records = []
    for body in _pages(url, params):
        page = body.get("trades")
        if (
            body.get("symbol") != ticker
            or not isinstance(page, list)
            or (not page and body.get("next_page_token"))
        ):
            raise DataError(f"Unexpected trade response for {ticker}")
        for row in page:
            try:
                stamp, price, size, trade_id, venue, tape, codes = (
                    row[k] for k in ("t", "p", "s", "i", "x", "z", "c")
                )
            except (KeyError, TypeError) as exc:
                raise DataError("Missing SIP trade fields") from exc
            if (
                not isinstance(stamp, str)
                or not stamp.endswith("Z")
                or type(price) not in (int, float)
                or not np.isfinite(price)
                or price <= 0
                or type(size) is not int
                or size <= 0
                or type(trade_id) is not int
                or not isinstance(venue, str)
                or not venue
                or not isinstance(tape, str)
                or tape not in {"A", "B", "C"}
                or not isinstance(codes, list)
                or not codes
                or not all(isinstance(c, str) and len(c) == 1 for c in codes)
            ):
                raise DataError("Invalid SIP trade fields")
            labels = _labels(codes, tape)
            records.append(
                (
                    stamp,
                    price,
                    size,
                    trade_id,
                    venue,
                    tape,
                    "|".join(codes),
                    labels,
                    labels != "regular",
                    bool({"7", "V"}.intersection(codes)),
                )
            )
    result = pd.DataFrame(
        records,
        columns=[
            "timestamp",
            "price",
            "size",
            "trade_id",
            "exchange",
            "tape",
            "conditions",
            "condition_labels",
            "is_special",
            "is_contingent",
        ],
    )
    try:
        times = pd.to_datetime(result.timestamp, format="ISO8601", utc=True)
    except (ValueError, OverflowError) as exc:
        raise DataError("Invalid SIP trade timestamps") from exc
    result["timestamp"] = times
    if (
        not times.is_monotonic_increasing
        or not times.between(q.start, q.end, inclusive="left").all()
        or result.duplicated(["timestamp", "exchange", "trade_id"]).any()
    ):
        raise DataError("Unexpected or duplicate SIP trades")
    return result.assign(source_id=ticker, currency="USD", volume_unit="shares")
