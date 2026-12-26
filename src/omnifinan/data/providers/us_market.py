"""US regular-session daily observations. Yahoo labels historical closes on a split basis."""

from functools import lru_cache

import numpy as np
import pandas as pd

from ..contracts import DataError, Query, UnsupportedQuery


@lru_cache(maxsize=1)
def _calendar():
    import pandas_market_calendars

    return pandas_market_calendars.get_calendar("NYSE")


@lru_cache(maxsize=16)
def schedule(start, end) -> pd.DataFrame:
    """Calendar labels use local session dates. All instants are UTC."""
    return _calendar().schedule(start.date(), (end - pd.Timedelta(days=1)).date())


def _history(symbol: str, q: Query) -> pd.DataFrame:
    import yfinance as yf
    from curl_cffi.requests import RequestsError
    from yfinance.exceptions import YFException

    try:
        return yf.Ticker(symbol).history(
            start=q.start.date().isoformat(),
            end=q.end.date().isoformat(),
            actions=True,
            interval="1d",
            auto_adjust=False,
            repair=False,
            raise_errors=True,
            timeout=20,
        )
    except (YFException, RequestsError, OSError, ValueError) as exc:
        raise DataError(f"Yahoo history failed for {symbol}: {type(exc).__name__}") from exc


def _daily(q: Query) -> pd.DataFrame:
    if q.as_of is not None:
        raise UnsupportedQuery("Yahoo does not provide historical publication versions")
    if q.interval != "1d" or q.session != "regular":
        raise UnsupportedQuery("US history requires 1d regular sessions")
    sessions = schedule(q.start, q.end)
    sessions = sessions.loc[sessions["market_close"] <= q.now]
    ticker = q.subject.split(":")[-1]
    if sessions.empty:
        return pd.DataFrame()
    frame = _history(ticker, q)
    if frame.empty:
        raise DataError(f"Yahoo returned no data for {ticker} during trading sessions")
    if not frame.columns.is_unique:
        raise DataError(f"Duplicate Yahoo fields for {ticker}")
    if not isinstance(frame.index, pd.DatetimeIndex):
        raise DataError("Yahoo history has no date index")
    if frame.index.tz is None or str(frame.index.tz) not in {"US/Eastern", "America/New_York"}:
        raise DataError(f"Expected US equity timestamps, received {frame.index.tz}")
    frame = frame.copy()
    frame.index = frame.index.tz_localize(None).normalize()
    if frame.index.has_duplicates:
        raise DataError(f"Duplicate sessions for {ticker}")
    frame = frame.join(sessions, how="inner").sort_index()
    frame["source_id"] = ticker
    frame["session_date"] = frame.index.strftime("%Y-%m-%d")
    return frame.reset_index(drop=True)


def fetch_bars(q: Query) -> pd.DataFrame:
    """Preserve Yahoo's OHLC, or apply its Adj Close/Close factor to all four prices."""
    if q.interval == "1m":
        from .us_minutes import fetch_yahoo

        return fetch_yahoo(q)
    if q.price_basis not in {"split_adjusted", "dividend_adjusted"}:
        raise UnsupportedQuery("Use split_adjusted or dividend_adjusted for Yahoo")
    daily = _daily(q)
    if daily.empty:
        return pd.DataFrame(
            columns=[
                "source_id",
                "session_date",
                "bar_start",
                "bar_end",
                "open",
                "high",
                "low",
                "close",
                "volume",
                "volume_unit",
                "currency",
                "quote_volume",
                "is_final",
            ]
        )
    required = {"Open", "High", "Low", "Close", "Volume"}
    if q.price_basis == "dividend_adjusted":
        required.add("Adj Close")
    if missing := required.difference(daily.columns):
        raise DataError(f"Missing Yahoo fields: {sorted(missing)}")
    for field in sorted(required):
        if daily[field].dtype.kind not in "iuf" or daily[field].isna().any():
            raise DataError(f"Missing or non-numeric Yahoo field: {field}")
    prices = daily[["Open", "High", "Low", "Close"]].astype(float)
    if q.price_basis == "dividend_adjusted":
        prices = prices.mul(daily["Adj Close"] / prices["Close"], axis=0)
    if not np.isfinite(prices).all().all() or (prices <= 0).any().any():
        raise DataError("Missing or invalid Yahoo OHLC")
    volume = daily["Volume"]
    if not np.isfinite(volume).all() or (volume < 0).any():
        raise DataError("Missing or invalid Yahoo volume")
    return daily[["source_id", "session_date"]].assign(
        bar_start=daily.market_open,
        bar_end=daily.market_close,
        open=prices.Open,
        high=prices.High,
        low=prices.Low,
        close=prices.Close,
        volume=volume,
        volume_unit="shares",
        currency="USD",
        quote_volume=None,
        is_final=True,
    )


def fetch_actions(q: Query) -> pd.DataFrame:
    """Events by ex-date. Yahoo history does not supply an announcement timestamp."""
    frame = _daily(q)
    if not frame.empty and not {"Dividends", "Stock Splits"}.issubset(frame):
        raise DataError("Incomplete Yahoo action fields")
    sessions = schedule(q.start, q.end)
    if len(frame) != int((sessions.market_close <= q.now).sum()):
        raise DataError("Cannot verify corporate actions across missing sessions")
    events = []
    for column, kind, unit in (
        ("Dividends", "dividend", "USD/share"),
        ("Stock Splits", "split", "ratio"),
        ("Capital Gains", "capital_gain", "USD/share"),
    ):
        if column not in frame:
            continue
        if frame[column].dtype.kind not in "iuf" or frame[column].isna().any():
            raise DataError(f"Missing or non-numeric Yahoo field: {column}")
        for symbol, day, amount in frame[["source_id", "session_date", column]].itertuples(
            index=False
        ):
            if not np.isfinite(amount) or amount < 0:
                raise DataError(f"Invalid {column} for {symbol} on {day}")
            if amount:
                events.append((symbol, day, kind, amount, unit, None))
    return pd.DataFrame(
        events,
        columns=[
            "source_id",
            "ex_date",
            "action",
            "value",
            "unit",
            "announced_at",
        ],
    ).sort_values("ex_date", ignore_index=True)
