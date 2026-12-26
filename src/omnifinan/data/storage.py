"""Opt-in storage for completed candles. Does not read, migrate or prune legacy files."""

import hashlib
import json
import os
from contextlib import nullcontext
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

from .contracts import CacheError, CacheMiss, DataError, Query


def _validate(frame: pd.DataFrame, q: Query, source: str, error=DataError) -> None:
    if frame.empty:
        return
    fields = ["open", "high", "low", "close"]
    required = {
        "bar_start",
        "bar_end",
        "session_date",
        "source_id",
        "currency",
        "is_final",
        "fetched_at",
        *fields,
    }
    volumes = ["volume", "quote_volume"]
    if not frame.columns.is_unique or not required.union(volumes, {"volume_unit"}).issubset(frame):
        raise error("Missing or duplicate fields in candle data")
    if frame[list(required)].isna().any().any():
        raise error("Missing fields in candle data")
    if not all(frame[k].dtype.kind in "iuf" for k in fields):
        raise error("Non-numeric candle prices")
    prices = frame[fields]
    if (
        not np.isfinite(prices).all().all()
        or (prices <= 0).any().any()
        or not frame.high.eq(prices.max(axis=1)).all()
        or not frame.low.eq(prices.min(axis=1)).all()
    ):
        raise error("Invalid OHLC values")
    if (
        not pd.api.types.is_bool_dtype(frame.is_final)
        or not frame.is_final.all()
        or frame.bar_start.duplicated().any()
        or (frame.bar_end > frame.fetched_at).any()
    ):
        raise error("Duplicate or unconfirmed candles")
    if source == "binance":
        unit, currency = q.subject.split(":")[2].split("/")
        expected_id = unit + currency
        valid = frame.bar_end.eq(frame.bar_start + q.step) & frame.bar_start.eq(
            frame.bar_start.dt.floor(q.step)
        )
    else:
        from .providers.us_minutes import session_bounds

        unit, currency = "shares", "USD"
        expected_id = q.subject.split(":")[-1]
        # UTC midnight can fall inside the previous New York post-market session.
        dates = pd.to_datetime(frame.session_date, utc=True)
        sessions = session_bounds(dates.min(), dates.max() + pd.Timedelta(days=1), q.session)
        if q.interval == "1m":
            sessions = sessions.set_index(sessions.index.strftime("%Y-%m-%d"))
            valid = (
                frame.bar_start.ge(frame.session_date.map(sessions.market_open))
                & frame.bar_end.le(frame.session_date.map(sessions.market_close))
                & frame.bar_start.eq(frame.bar_start.dt.floor("min"))
                & frame.bar_end.eq(frame.bar_start + q.step)
            )
        else:
            ends = sessions.set_index("market_open")["market_close"]
            valid = frame.bar_end.eq(frame.bar_start.map(ends))
    if (
        not valid.all()
        or not frame.source_id.eq(expected_id).all()
        or not frame.session_date.eq(
            (
                frame.bar_start
                if source == "binance"
                else frame.bar_start.dt.tz_convert("America/New_York")
            ).dt.strftime("%Y-%m-%d")
        ).all()
    ):
        raise error("Inconsistent source or session boundaries")
    if not frame.currency.eq(currency).all():
        raise error("Inconsistent quote currency")
    activity = ["trade_count", "taker_buy_volume", "taker_buy_quote_volume"]
    if q.price_basis in {"mark", "index"}:
        fields = volumes + ["volume_unit"] + [name for name in activity if name in frame]
        if frame[fields].notna().any().any():
            raise error("Mark and index candles cannot have reported volume")
        return
    if frame.volume_unit.isna().any() or not frame.volume_unit.eq(unit).all():
        raise error("Inconsistent volume unit")
    if source != "binance" and frame.quote_volume.notna().any():
        raise error("US candles do not report quote volume")
    for name in volumes if source == "binance" else ["volume"]:
        values = frame[name]
        if (
            values.dtype.kind not in "iuf"
            or values.isna().any()
            or not np.isfinite(values).all()
            or (values < 0).any()
        ):
            raise error(f"Invalid {name} in candle data")
    if source != "binance" and q.interval == "1m":
        if (frame.volume <= 0).any() or (frame.volume % 1 != 0).any():
            raise error("Expected a positive whole-share volume in US minute data")
    if source == "binance" and any(name in frame for name in activity):
        if not set(activity).issubset(frame) or frame[activity].isna().any().any():
            raise error("Missing Binance trade activity")
        if frame.trade_count.dtype.kind not in "iu" or (frame.trade_count < 0).any():
            raise error("Invalid Binance trade count")
        for name in volumes:
            buys = frame[f"taker_buy_{name}"]
            if buys.dtype.kind not in "iuf" or not buys.between(0, frame[name]).all():
                raise error(f"Invalid Binance taker buy {name}")


def _read(path: Path, identity: dict, q: Query) -> pd.DataFrame:
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return pd.DataFrame()
    except (OSError, UnicodeError) as exc:
        raise CacheError(f"Cannot read {path}: {exc}") from exc
    try:
        saved = json.loads(text)
        if (
            saved["identity"] != identity
            or not isinstance(saved["records"], list)
            or not all(isinstance(row, dict) for row in saved["records"])
        ):
            raise CacheError(f"Invalid cache identity or records in {path}")
        frame = pd.DataFrame.from_records(saved["records"])
        for column in ("bar_start", "bar_end", "fetched_at"):
            times = pd.to_datetime(frame[column], format="ISO8601")
            if not isinstance(times.dtype, pd.DatetimeTZDtype):
                raise CacheError(f"Missing timezone for {column} in {path}")
            frame[column] = times.dt.tz_convert("UTC")
        # datetime.now(UTC) writes microseconds. Pandas may infer nanoseconds
        # on ISO reads. Keep the same dtype without rounding a malformed value.
        frame["fetched_at"] = frame.fetched_at.array.as_unit("us", round_ok=False)
        if frame.bar_start.duplicated().any() or frame.fetched_at.isna().any():
            raise CacheError(f"Invalid bar keys in {path}")
        _validate(frame, q, identity["source"], CacheError)
        return frame
    except (ValueError, KeyError, TypeError) as exc:
        raise CacheError(f"Malformed dataset {path}") from exc


def _write(path: Path, identity: dict, frame: pd.DataFrame) -> None:
    out = frame.copy()
    for column in ("bar_start", "bar_end", "fetched_at"):
        out[column] = out[column].map(lambda ts: ts.isoformat())
    payload = {"identity": identity, "records": out.to_dict("records")}
    tmp = NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
    try:
        with tmp:
            json.dump(payload, tmp, allow_nan=False, separators=(",", ":"))
        os.replace(tmp.name, path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def _gaps(missing, step):
    """Return contiguous missing ranges, including holes inside the requested window."""
    begin = last = missing[0]
    for ts in missing[1:]:
        if ts != last + step:
            yield begin, last + step
            begin = ts
        last = ts
    yield begin, last + step


def _dataset(q, source, cache):
    if cache is True:
        root = os.environ.get("OMNIX_PATH")
        if not root:
            raise CacheError("Set OMNIX_PATH or pass an explicit cache directory")
        cache = Path(root) / "omnifinan"
    folder = Path(cache) / "datasets" / "bars_v2"
    key = dict(
        source=source,
        subject=q.subject,
        interval=q.interval,
        basis=q.price_basis,
        session=q.session,
        version=2,
    )
    if source == "yahoo" and q.interval == "1m":
        # Avoid pulling older, expired intraday ranges into new requests.
        key.update(start=q.start.isoformat(), end=q.end.isoformat())
    name = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()
    return folder / f"{name}.json", key


def _snapshot(path, key, q, expected, refresh):
    old = _read(path, key, q)
    missing = expected if old.empty else expected.difference(old.bar_start)
    if refresh:
        status = "refreshed"
    elif old.empty:
        status = "miss"
    else:
        status = "hit" if missing.empty else "extended"
    return old, missing, status


def sip_window(q, expected, cache, refresh):
    """Plan before grouping symbols. load_bars rechecks under the writer lock."""
    if refresh or cache is None or cache is False or expected.empty:
        return expected
    path, key = _dataset(q, "alpaca", cache)
    return _snapshot(path, key, q, expected, False)[1]


def inspect_bars_cache(
    q: Query, source: str, expected: pd.DatetimeIndex, cache, refresh: bool = False
) -> dict:
    """Inspect coverage of the requested grid without locking, writing or fetching."""
    missing = expected
    if expected.empty:
        status = "no_sessions"
    elif cache is False or cache is None:
        status = "disabled"
    else:
        path, key = _dataset(q, source, cache)
        _, missing, status = _snapshot(path, key, q, expected, refresh)
    return {
        "status": status,
        "expected": len(expected),
        "cached_rows": len(expected) - len(missing),
        "missing_count": len(missing),
    }


def _write_lock(path):
    from filelock import FileLock, Timeout

    try:
        path.parent.mkdir(exist_ok=True, parents=True)
        # Catch lock acquisition errors only. A provider may also raise OSError.
        return FileLock(str(path) + ".lock").acquire(timeout=60)
    except (OSError, Timeout) as exc:
        raise CacheError(f"Cannot access {path}: {exc}") from exc


def _extend(q, source, old, missing, download):
    if source == "alpaca":
        fetched = download(q)
        new = fetched[fetched.bar_start.isin(missing)]
        if old.empty:
            return new
        keep = old[~old.bar_start.isin(missing)]
        combined = pd.concat([keep, new], ignore_index=True)
        combined.attrs.update(fetched.attrs)
        return combined
    if source == "yahoo" and q.interval == "1m":
        return download(q)
    if source == "yahoo":
        # A new split/dividend can change ALL older prices. Never splice vintages.
        if not old.empty:
            labels = old.session_date
            q = replace(
                q,
                start=min(q.start, pd.Timestamp(labels.min(), tz="UTC")),
                end=max(q.end, pd.Timestamp(labels.max(), tz="UTC") + pd.Timedelta(days=1)),
            )
        combined = download(q)
        if not old.empty and not old.bar_start.isin(combined.bar_start).all():
            raise DataError("Yahoo refresh lost previously observed sessions")
        return combined
    parts = [download(replace(q, start=start, end=end)) for start, end in _gaps(missing, q.step)]
    new = pd.concat(parts, ignore_index=True)
    if new.bar_start.duplicated().any() or not new.bar_start.isin(missing).all():
        raise DataError("Unrequested or duplicate candles")
    keep = old if old.empty else old[~old.bar_start.isin(missing)]
    return new if keep.empty else pd.concat([keep, new], ignore_index=True)


def _empty_bars(source):
    # Match the feed's empty result without invoking a provider.
    times = ["session_date", "bar_start", "bar_end"]
    details = ["currency", "quote_volume"]
    if source == "binance":
        times = ["bar_start", "bar_end", "session_date"]
        details = [
            "quote_volume",
            "trade_count",
            "taker_buy_volume",
            "taker_buy_quote_volume",
            "currency",
        ]
    fields = ["open", "high", "low", "close", "volume", "volume_unit"]
    return pd.DataFrame(columns=["source_id", *times, *fields, *details, "is_final"]).assign(
        fetched_at=datetime.now(UTC)
    )


def load_bars(
    q: Query,
    source: str,
    expected: pd.DatetimeIndex,
    fetch,
    cache,
    refresh: bool,
    *,
    cache_only: bool = False,
    trace: dict | None = None,
) -> pd.DataFrame:
    """Read one identity. A cache-only query observes one atomic file snapshot."""
    disabled = cache is None or cache is False
    if cache_only and (disabled or refresh):
        raise ValueError("cache_only requires cache=True or a directory and excludes refresh=True")
    stats = {} if trace is None else trace
    stats.update(reused_rows=0, fetched_rows=0)

    def download(query):
        frame = fetch(query).assign(fetched_at=datetime.now(UTC))
        stats["fetched_rows"] += len(frame)
        _validate(frame, query, source)
        return frame

    if expected.empty:
        stats["status"] = "no_sessions"
        return _empty_bars(source)
    if disabled:
        stats["status"] = "disabled"
        return download(q)

    path, key = _dataset(q, source, cache)
    with nullcontext() if cache_only else _write_lock(path):
        old, missing, stats["status"] = _snapshot(path, key, q, expected, refresh)
        if cache_only and not missing.empty:
            raise CacheMiss(
                f"{source} cache for {q.subject} lacks {len(missing)} of {len(expected)} candles"
                f" starting at {missing[0].isoformat()}",
                source=source,
                dataset="bars",
                subject=q.subject,
            )
        if refresh:
            missing = expected
        if missing.empty or source in {"binance", "alpaca"}:
            stats["reused_rows"] = len(expected) - len(missing)
        if not missing.empty:
            old = _extend(q, source, old, missing, download)
            if not old.empty and missing.isin(old.bar_start).all():
                try:
                    _write(path, key, old.sort_values("bar_start"))
                except OSError as exc:
                    raise CacheError(f"Cannot write {path}: {exc}") from exc
        return old[old.bar_start.isin(expected)].sort_values("bar_start", ignore_index=True)
