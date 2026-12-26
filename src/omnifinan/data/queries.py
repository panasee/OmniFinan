"""Free research feeds. Queries use [start, end), never the machine's local timezone."""

import re
from dataclasses import replace
from datetime import UTC, date, datetime, time
from pathlib import Path
from typing import Sequence
from zoneinfo import ZoneInfo

import pandas as pd

from .contracts import CacheMiss, DataError, DataResult, IncompleteData, Query, UnsupportedQuery
from .providers import binance, edgar, fred, us_market, us_minutes
from .providers.headlines import FED_FEEDS, fetch_headlines
from .storage import load_bars, sip_window

Subjects = str | Sequence[str]
Boundary = str | date | datetime
_READERS = {
    ("binance", "bars"): binance.fetch_bars,
    ("binance", "funding"): binance.fetch_funding,
    ("binance", "open_interest"): binance.fetch_open_interest,
    ("yahoo", "bars"): us_market.fetch_bars,
    ("alpaca", "bars"): us_minutes.fetch_sip,
    ("alpaca", "trades"): us_minutes.fetch_trades,
    ("yahoo", "actions"): us_market.fetch_actions,
    ("sec", "filings"): edgar.fetch_filings,
    ("sec", "facts"): edgar.fetch_facts,
    ("fred", "macro"): fred.fetch_macro,
    ("fred_csv", "macro"): fred.fetch_latest_csv,
}


def capabilities(source: str | None = None, dataset: str | None = None) -> list[dict]:
    """Describe implemented capabilities, not network availability or account entitlements."""
    rows = []
    for feed, kind in (*_READERS, ("yahoo", "headlines"), ("fed", "headlines")):
        if (source and feed != source) or (dataset and kind != dataset):
            continue
        info = dict(source=feed, dataset=kind, as_of=None, credential=None)
        if kind == "headlines":
            info.update(
                products=list(FED_FEEDS) if feed == "fed" else ["US:STOCK", "US:ETF"],
                history="latest snapshot only",
            )
        elif feed == "binance":
            info.update(
                products=["PERP", "SPOT"] if kind == "bars" else ["PERP"],
                pairs=["BTC/USDT", "ETH/USDT"],
            )
            if kind == "bars":
                info.update(
                    intervals=binance.BAR_INTERVALS, bases=["trade", "mark (perp)", "index (perp)"]
                )
            if kind == "open_interest":
                info.update(intervals=binance.OI_INTERVALS, history="latest month")
        elif feed == "yahoo":
            info.update(products=["US:STOCK", "US:ETF"], intervals=["1d"], session="regular")
            if kind == "bars":
                info.update(
                    intervals=["1d", "1m"],
                    bases=["split_adjusted", "dividend_adjusted"],
                    minute_bases=["split_adjusted"],
                )
        elif feed == "alpaca":
            info.update(
                products=["US:STOCK", "US:ETF"],
                bases=["raw"],
                feed="sip",
                credential="APCA_API_KEY_ID,APCA_API_SECRET_KEY",
                history="historical SIP, at least 15 minutes delayed",
            )
            if kind == "bars":
                info.update(
                    intervals=["1m"], session="regular", sessions=["regular", "pre", "post"]
                )
            else:
                info.update(session="all", boundaries="timezone-aware timestamps")
        elif feed == "sec":
            info.update(credential="SEC_USER_AGENT", as_of="EDGAR acceptance instant")
        elif feed == "fred":
            info.update(credential="FRED_API_KEY", as_of="date")
        else:
            info.update(history="latest values only, no units or vintages")
        rows.append(info)
    return rows


def resolve(identifier: str) -> str:
    """Validate and normalize a qualified identifier; this does not verify a listing."""
    name = identifier.strip().upper()
    if name in FED_FEEDS:
        return name
    if re.fullmatch(r"US:(STOCK|ETF):[A-Z][A-Z0-9-]{0,14}", name):
        return name
    if re.fullmatch(r"FRED:[A-Z0-9_.-]+", name):
        return name
    if re.fullmatch(r"BINANCE:(SPOT|PERP):(BTC|ETH)[/-]?USDT(:USDT)?", name):
        _, product, pair, *settle = name.split(":")
        if (product == "PERP") != bool(settle):
            raise UnsupportedQuery(
                "Specify settlement currency only for perpetuals, e.g. BINANCE:PERP:BTC/USDT:USDT"
            )
        return name.replace(pair, pair[:3] + "/USDT")
    raise UnsupportedQuery(
        f"Ambiguous or unsupported identifier {identifier!r}. Use an explicit market and product"
    )


def _parse(value: Boundary) -> tuple[datetime, date | None]:
    if isinstance(value, str):
        if re.fullmatch(r"\d{4}-\d\d-\d\d", value):
            value = date.fromisoformat(value)
        else:
            parsed = datetime.fromisoformat(value)
            # datetime truncates sub-microseconds, which can move a half-open boundary.
            if fraction := re.search(r"[.,](\d{7,})", value):
                if fraction[1][9:].strip("0"):
                    raise ValueError("Timestamps support at most nanosecond precision")
                parsed = pd.to_datetime(value.replace(",", "."), format="ISO8601")
            value = parsed
    if isinstance(value, datetime):
        if value.utcoffset() is None:
            raise ValueError("Timestamps require an explicit timezone")
        return value.astimezone(UTC), None
    if isinstance(value, date):
        return datetime.combine(value, time.min, UTC), value
    raise TypeError("Expected an ISO date or a timezone-aware timestamp")


def _items(values: Subjects) -> tuple[str, ...]:
    items = (values,) if isinstance(values, str) else tuple(values)
    if not items or any(not isinstance(v, str) or not v.strip() for v in items):
        raise ValueError("Provide at least one nonempty identifier")
    return tuple(v.strip() for v in items)


def _subject(value: str, source: str) -> str:
    if source == "sec":
        issuer = value.upper().removeprefix("US:STOCK:")
        if not re.fullmatch(r"[A-Z][A-Z0-9-]{0,14}|\d{1,10}", issuer):
            raise UnsupportedQuery("Supply a CIK or an unambiguous US ticker")
        return issuer.zfill(10) if issuer.isdecimal() else issuer
    name = resolve(value)
    prefix = {
        "binance": "BINANCE:",
        "yahoo": "US:",
        "alpaca": "US:",
        "fed": "FED:",
        "fred": "FRED:",
        "fred_csv": "FRED:",
    }[source]
    if not name.startswith(prefix):
        raise UnsupportedQuery(f"{source} does not cover {name}")
    return name


def _grid(q: Query, source: str, dataset: str) -> pd.DatetimeIndex:
    if source in {"yahoo", "alpaca"} and q.interval == "1m":
        return us_minutes.grid(q)
    if source == "yahoo":
        sessions = us_market.schedule(q.start, q.end)
        return pd.DatetimeIndex(sessions.loc[sessions.market_close <= q.now, "market_open"])
    intervals = binance.BAR_INTERVALS if dataset == "bars" else binance.OI_INTERVALS
    if q.interval not in intervals:
        raise UnsupportedQuery(f"Unsupported {dataset} interval {q.interval}")
    step = q.step
    first = pd.Timestamp(q.start).ceil(step)
    stop = min(q.end, q.now)
    if first >= stop:
        return pd.DatetimeIndex([], tz="UTC")
    index = pd.date_range(first, stop, freq=step, inclusive="left")
    return index[index + step <= stop] if dataset == "bars" else index


def _one(q: Query, source: str, dataset: str, expected, cache, refresh, cache_only, reader=None):
    reader = reader or _READERS[source, dataset]
    if dataset == "bars":
        trace = {}
        frame = load_bars(
            q, source, expected, reader, cache, refresh, cache_only=cache_only, trace=trace
        )
        frame["price_basis"] = q.price_basis
    else:
        frame = reader(q).assign(fetched_at=datetime.now(UTC))
    if dataset in {"bars", "open_interest"}:
        frame["interval"] = q.interval
    frame["instrument_id"] = q.subject
    frame["source"] = source
    coverage = {"complete": True, "rows": len(frame)}
    if dataset == "bars":
        coverage["cache"] = trace
        if "rejected_ohlcv" in frame.attrs:
            coverage["rejected_ohlcv"] = frame.attrs["rejected_ohlcv"]
    if expected is not None:
        key = "bar_start" if dataset == "bars" else "observed_at"
        if frame[key].duplicated().any() or not frame[key].isin(expected).all():
            raise DataError(f"Unexpected {dataset} timestamps for {q.subject}")
        missing = expected[~expected.isin(frame[key])]
        coverage.update(
            expected=len(expected),
            missing_count=len(missing),
            first_missing=missing[0].isoformat() if len(missing) else None,
        )
        coverage["complete"] = not len(missing)
    if dataset == "macro" and frame.value.isna().any():
        coverage.update(complete=False, null_observations=int(frame.value.isna().sum()))
    return frame, coverage


def _request(
    dataset,
    source,
    start,
    end,
    *,
    as_of=None,
    versions="latest_visible",
    interval="1d",
    price_basis="",
    session="",
    options=None,
    cache=None,
    refresh=False,
    cache_only=False,
):
    if (source, dataset) not in _READERS:
        raise UnsupportedQuery(f"Unsupported source/dataset: {source}/{dataset}")
    if dataset == "bars":
        if not isinstance(cache_only, bool) or not isinstance(refresh, bool):
            raise TypeError("cache_only and refresh must be boolean")
        if cache_only and (cache is None or cache is False or refresh):
            raise ValueError("cache_only requires a cache and cannot be used with refresh")
        if price_basis is None:
            price_basis = {"yahoo": "split_adjusted", "alpaca": "raw"}.get(source, "trade")
        if session is None:
            session = "24x7" if source == "binance" else "regular"
        if source == "alpaca":
            if (
                session not in {"regular", "pre", "post"}
                or interval != "1m"
                or price_basis != "raw"
            ):
                raise UnsupportedQuery("Alpaca SIP requires raw 1m regular, pre or post sessions")
        elif source == "yahoo":
            if session != "regular" or interval not in {"1d", "1m"}:
                raise UnsupportedQuery("Yahoo requires regular daily sessions or 1m")
            if interval == "1m" and price_basis != "split_adjusted":
                raise UnsupportedQuery("Yahoo 1m requires split_adjusted prices")
            if price_basis not in {"split_adjusted", "dividend_adjusted"}:
                raise UnsupportedQuery("Use split_adjusted or dividend_adjusted for Yahoo")
        else:
            if session != "24x7":
                raise UnsupportedQuery("Binance requires 24x7 sessions")
            if price_basis not in {"trade", "mark", "index"}:
                raise UnsupportedQuery("Use trade, mark or index for Binance")
    if versions not in {"all", "latest_visible"}:
        raise ValueError("versions must be 'all' or 'latest_visible'")
    left, ld = _parse(start)
    right, rd = _parse(end)
    if left >= right:
        raise ValueError("start must precede exclusive end")
    if dataset == "trades":
        if ld is not None or rd is not None:
            raise ValueError("SIP trades require timezone-aware timestamps")
    elif source != "binance" and (ld is None or rd is None):
        raise ValueError(f"{source} requires calendar dates for start and end")
    cutoff, day = _parse(as_of) if as_of is not None else (None, None)
    if cutoff and source in {"yahoo", "alpaca", "binance"}:
        raise UnsupportedQuery(f"{source} cannot prove historical data availability")
    if cutoff and not day and source == "fred":
        raise UnsupportedQuery("FRED supports date precision only")
    now = datetime.now(UTC)
    if left > now:
        raise ValueError("start is in the future")
    if day:
        tz = ZoneInfo("America/New_York" if source == "sec" else "America/Chicago")
        cutoff = datetime.combine(day, time.max, tz).astimezone(UTC)
    if cutoff and cutoff > now:
        raise ValueError("as_of must be a completed day or past instant")

    meta = dict(
        dataset=dataset,
        source=source,
        start=left.isoformat(),
        end=right.isoformat(),
        as_of=str(as_of) if as_of is not None else None,
        versions=versions,
        interval=interval if dataset in {"bars", "open_interest"} else None,
        price_basis=price_basis,
        session=session,
        options=options or {},
    )
    if dataset == "bars":
        meta.update(cache_only=cache_only, refresh=refresh)
    base = Query(
        subject="",
        start=left,
        end=right,
        as_of=cutoff,
        as_of_date=day,
        interval=interval,
        price_basis=price_basis,
        session=session,
        versions=versions,
        options=options or {},
        now=now,
    )
    expected = _grid(base, source, dataset) if dataset in {"bars", "open_interest"} else None
    return base, meta, expected


def _prepare(dataset, source, start, end, **options):
    """Tag shared window and grid errors before individual subjects are available."""
    try:
        return _request(dataset, source, start, end, **options)
    except DataError as exc:
        exc.source, exc.dataset = source, dataset
        raise


def _query(
    dataset,
    values,
    source,
    start,
    end,
    *,
    allow_partial=False,
    workers=1,
    cache=None,
    refresh=False,
    cache_only=False,
    **options,
):
    base, meta, expected = _prepare(
        dataset,
        source,
        start,
        end,
        cache=cache,
        refresh=refresh,
        cache_only=cache_only,
        **options,
    )

    reader = None

    def prepare(subjects):
        nonlocal reader
        if source != "alpaca" or dataset != "bars" or cache_only or expected.empty:
            return
        windows = {}
        for name, error in subjects.items():
            if error is None:
                try:
                    windows[name] = sip_window(
                        replace(base, subject=name), expected, cache, refresh
                    )
                except DataError as exc:
                    exc.source, exc.dataset, exc.subject = source, dataset, name
                    if not allow_partial:
                        raise
                    subjects[name] = exc
        reader = us_minutes.batch_reader(windows, expected, base.now)

    def read(name):
        return _one(
            replace(base, subject=name),
            source,
            dataset,
            expected,
            cache,
            refresh,
            cache_only,
            reader,
        )

    return _batch(values, meta, read, allow_partial, workers, prepare=prepare)


def _subjects(values, meta, allow_partial):
    """Resolve the entire request before any provider or cache access."""
    source, dataset = meta["source"], meta["dataset"]
    subjects = {}
    for item in _items(values):
        name = item
        error = None
        try:
            name = _subject(item, source)
            if source == "binance" and name.startswith("BINANCE:SPOT:"):
                if dataset != "bars" or meta["price_basis"] != "trade":
                    raise UnsupportedQuery("Spot instruments only support trade bars")
        except DataError as exc:
            exc.source, exc.dataset, exc.subject = source, dataset, name
            if not allow_partial:
                raise
            error = exc
        if name in subjects:
            raise ValueError(f"Duplicate request for {name}")
        subjects[name] = error
    return subjects


def _ordered_reads(subjects, read, workers):
    """Limit outstanding requests even when a strict batch fails early."""
    if workers == 1 or len(subjects) < 2:
        for name in subjects:
            yield read(name)
        return

    from collections import deque
    from concurrent.futures import ThreadPoolExecutor
    from itertools import islice

    workers = min(workers, len(subjects))
    names = iter(subjects)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = deque(pool.submit(read, key) for key in islice(names, workers))
        while pending:
            yield pending.popleft().result()
            if (key := next(names, None)) is not None:
                pending.append(pool.submit(read, key))


def _batch(values, meta, read, allow_partial, workers, *, prepare=None):
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError("workers must be a positive integer")
    if not isinstance(allow_partial, bool):
        raise TypeError("allow_partial must be a boolean")
    subjects = _subjects(values, meta, allow_partial)
    if prepare is not None:
        prepare(subjects)
    source, dataset = meta["source"], meta["dataset"]

    def fetch(name):
        if subjects[name] is not None:
            return name, None, None, subjects[name]
        try:
            frame, status = read(name)
        except DataError as exc:
            exc.source, exc.dataset, exc.subject = source, dataset, name
            if not allow_partial:
                raise
            return name, None, None, exc
        if status["complete"]:
            return name, frame, status, None
        gap = IncompleteData(
            f"{name} has gaps: {status}", source=source, dataset=dataset, subject=name
        )
        if not allow_partial:
            raise gap
        return name, frame, status, gap

    coverage, issues, frames = {}, [], []
    for name, frame, status, error in _ordered_reads(subjects, fetch, workers):
        coverage[name] = status if status is not None else {"complete": False, "rows": 0}
        if error is not None:
            issues.append(error.as_dict())
            if frame is None or frame.empty:
                continue
        frames.append(frame)
    if not frames:
        raise IncompleteData(
            f"No successful subjects: {issues}", source=source, dataset=dataset, issues=issues
        )
    return DataResult(pd.concat(frames, ignore_index=True), meta, coverage, issues)


def trades(
    instruments: Subjects,
    *,
    source: str = "alpaca",
    start: str | datetime,
    end: str | datetime,
    allow_partial: bool = False,
) -> DataResult:
    """Historical SIP prints in [start, end). Use short timezone-aware windows.

    Includes all reported conditions. Each row contributes its size once.
    Condition flags describe reported prints, not OHLC or volume eligibility.
    """
    return _query(
        "trades",
        instruments,
        source,
        start,
        end,
        price_basis="raw",
        session="all",
        allow_partial=allow_partial,
    )


def ibkr_minutes(
    instrument: str, snapshot: dict, *, start: str | date, end: str | date
) -> DataResult:
    """Validate one external IBKR Last snapshot for full US regular sessions.

    The caller must bind the response to its requested US contract. The history
    response itself does not identify the contract or specify volume units.
    No account access, requests, substitutions or partial results.
    """
    name = resolve(instrument)
    if not name.startswith("US:") or not isinstance(snapshot, dict):
        raise UnsupportedQuery("Provide a US instrument and an IBKR history object")
    left, ld = _parse(start)
    right, rd = _parse(end)
    now = datetime.now(UTC)
    if ld is None or rd is None or left >= right or left > now:
        raise ValueError("Supply an ordered calendar date range starting no later than today")
    q = Query(name, left, right, interval="1m", session="regular", price_basis="last", now=now)
    expected = us_minutes.grid(q)
    frame = us_minutes.read_ibkr(snapshot, name.split(":")[-1], expected)
    missing = expected.difference(frame.bar_start)
    if expected.empty or len(missing):
        detail = (
            f"{len(missing)} gaps from {missing[0].isoformat()}"
            if len(missing)
            else "no completed minutes"
        )
        raise IncompleteData(f"{name}: {detail}", source="ibkr", dataset="bars", subject=name)
    frame = frame.assign(instrument_id=name, source="ibkr", interval="1m", price_basis="last")
    meta = dict(
        dataset="bars",
        source="ibkr",
        interval="1m",
        session="regular",
        price_basis="last",
        start=left.isoformat(),
        end=right.isoformat(),
        validated_at=now.isoformat(),
        identity="caller_supplied",
        volume_unit="provider_reported",
    )
    coverage = {name: dict(complete=True, rows=len(frame), expected=len(expected), missing_count=0)}
    return DataResult(frame, meta, coverage, [])


def plan_bars(
    instruments: Subjects,
    *,
    source: str,
    start: Boundary,
    end: Boundary,
    interval: str = "1d",
    price_basis: str | None = None,
    session: str | None = None,
    as_of: Boundary | None = None,
    cache: Path | str | bool | None = None,
    refresh: bool = False,
    cache_only: bool = False,
    min_bars: int = 1,
) -> dict:
    """Check the calendar, local cache and minimum history without network or writes.

    Use the same window, cache and price settings as bars(). can_query only
    describes local feasibility. Network subjects still need a successful
    provider response. min_bars counts completed candles per instrument.
    """
    from .storage import inspect_bars_cache

    if isinstance(min_bars, bool) or not isinstance(min_bars, int) or min_bars < 1:
        raise ValueError("min_bars must be a positive integer")
    base, meta, expected = _prepare(
        "bars",
        source,
        start,
        end,
        interval=interval,
        price_basis=price_basis,
        session=session,
        as_of=as_of,
        cache=cache,
        refresh=refresh,
        cache_only=cache_only,
    )
    subjects = _subjects(instruments, meta, allow_partial=True)
    issues, network, checks = [], [], {}
    if len(expected) < min_bars:
        issues.append(
            IncompleteData(
                f"Only {len(expected)} completed bars per subject, need {min_bars}",
                source=source,
                dataset="bars",
            ).as_dict()
        )
    for name, error in subjects.items():
        if error is not None:
            issues.append(error.as_dict())
            continue
        try:
            info = inspect_bars_cache(replace(base, subject=name), source, expected, cache, refresh)
        except DataError as exc:
            exc.source, exc.dataset, exc.subject = source, "bars", name
            issues.append(exc.as_dict())
            continue
        checks[name] = info
        if info["missing_count"] or (refresh and len(expected)):
            if cache_only:
                issues.append(
                    CacheMiss(
                        f"{info['missing_count']} requested bars missing from cache",
                        source=source,
                        dataset="bars",
                        subject=name,
                    ).as_dict()
                )
            else:
                network.append(name)
    return {
        "meta": meta,
        "min_bars": min_bars,
        "expected": len(expected),
        "subjects": checks,
        "network_subjects": network,
        "can_query": not issues,
        "issues": issues,
    }


def headlines(
    subjects: Subjects,
    *,
    source: str,
    limit: int = 10,
    allow_partial: bool = False,
    workers: int = 1,
) -> DataResult:
    """Latest public headline metadata per subject. This is a snapshot, not an archive."""
    if source not in {"yahoo", "fed"}:
        raise UnsupportedQuery(
            f"Unsupported headline source: {source}", source=source, dataset="headlines"
        )
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise ValueError("limit must be a positive integer")

    def read(name):
        frame = fetch_headlines(name, source, limit)
        frame = frame.assign(instrument_id=name, source=source, fetched_at=datetime.now(UTC))
        status = dict(complete=True, rows=len(frame), history_complete=False)
        return frame, status

    meta = dict(dataset="headlines", source=source, scope="latest_snapshot", limit=limit)
    return _batch(subjects, meta, read, allow_partial, workers)


def bars(
    instruments: Subjects,
    *,
    source: str,
    start: Boundary,
    end: Boundary,
    interval: str = "1d",
    price_basis: str | None = None,
    session: str | None = None,
    as_of: Boundary | None = None,
    allow_partial: bool = False,
    workers: int = 1,
    cache: Path | str | bool | None = None,
    refresh: bool = False,
    cache_only: bool = False,
) -> DataResult:
    """Completed candles in [start, end). Optional cache directory or True for OMNIX_PATH.

    Yahoo defaults to split_adjusted regular daily sessions. Use dividend_adjusted
    for adjusted daily OHLC. US 1m supports Yahoo split_adjusted and Alpaca
    historical SIP raw. Binance defaults to 24x7 trade prices. Perpetual mark
    and index bars have no volume. No bar source supports as_of. Coverage is
    checked against completed sessions or intervals. Call require_complete()
    before comparing instruments. Use plan_bars() before a large query.
    cache_only=True requires an explicit cache and never fetches missing rows.
    workers sets the maximum parallelism across instruments. Default is serial.
    """
    return _query(
        "bars",
        instruments,
        source,
        start,
        end,
        interval=interval,
        price_basis=price_basis,
        session=session,
        as_of=as_of,
        allow_partial=allow_partial,
        workers=workers,
        cache=cache,
        refresh=refresh,
        cache_only=cache_only,
    )


def actions(
    instruments: Subjects,
    *,
    start: Boundary,
    end: Boundary,
    source: str = "yahoo",
    as_of: Boundary | None = None,
    allow_partial: bool = False,
    workers: int = 1,
) -> DataResult:
    """US splits, dividends and ETF capital gains by ex-date."""
    return _query(
        "actions",
        instruments,
        source,
        start,
        end,
        session="regular",
        as_of=as_of,
        allow_partial=allow_partial,
        workers=workers,
    )


def filings(
    issuer: Subjects,
    *,
    start: Boundary,
    end: Boundary,
    forms: Subjects = (),
    as_of: Boundary | None = None,
    allow_partial: bool = False,
    workers: int = 1,
) -> DataResult:
    """SEC submissions by filing date. Supply a CIK to avoid today's ticker mapping."""
    selected = tuple(f.upper() for f in _items(forms)) if forms else ()
    return _query(
        "filings",
        issuer,
        "sec",
        start,
        end,
        as_of=as_of,
        options={"forms": selected},
        allow_partial=allow_partial,
        workers=workers,
    )


def facts(
    issuer: Subjects,
    *,
    concepts: Subjects,
    start: Boundary,
    end: Boundary,
    period: str = "all",
    as_of: Boundary | None = None,
    versions: str = "latest_visible",
    allow_partial: bool = False,
    workers: int = 1,
) -> DataResult:
    """SEC entity-wide XBRL facts by period end, selected by acceptance time.

    Use a CIK for historical identity, SEC_USER_AGENT for access and [start, end)
    for period ends. An as_of date includes the New York day. An instant needs
    an offset. Request period="all", versions="all" before quarterly_flows so
    cumulative statements and subsequent confirmations remain available.
    """
    return _query(
        "facts",
        issuer,
        "sec",
        start,
        end,
        as_of=as_of,
        versions=versions,
        options={"concepts": _items(concepts), "period": period},
        allow_partial=allow_partial,
        workers=workers,
    )


def macro(
    series: Subjects,
    *,
    start: Boundary,
    end: Boundary,
    as_of: Boundary | None = None,
    versions: str = "latest_visible",
    source: str = "fred",
    allow_partial: bool = False,
    workers: int = 1,
) -> DataResult:
    """FRED by observation date. Select fred_csv explicitly for keyless latest values.

    Only fred supports as_of dates and versions="all", with FRED_API_KEY.
    Published nulls, including holidays, fail strict queries. To inspect them,
    set allow_partial=True and check coverage and issues before using the frame.
    The CSV view has no publication history or units.
    """
    return _query(
        "macro",
        series,
        source,
        start,
        end,
        as_of=as_of,
        versions=versions,
        allow_partial=allow_partial,
        workers=workers,
    )


def funding(
    contracts: Subjects,
    *,
    start: Boundary,
    end: Boundary,
    as_of: Boundary | None = None,
    allow_partial: bool = False,
    workers: int = 1,
) -> DataResult:
    """Actual USD-M settlement events, with rates expressed as fractions.

    Use qualified perpetual IDs, such as BINANCE:PERP:BTC/USDT:USDT.
    The [start, end) window uses actual settlement times including milliseconds.
    Coverage records retrieval success without assuming a settlement schedule.
    This source cannot answer as_of queries.
    """
    return _query(
        "funding",
        contracts,
        "binance",
        start,
        end,
        as_of=as_of,
        allow_partial=allow_partial,
        workers=workers,
    )


def open_interest(
    contracts: Subjects,
    *,
    start: Boundary,
    end: Boundary,
    interval: str = "1h",
    as_of: Boundary | None = None,
    allow_partial: bool = False,
    workers: int = 1,
) -> DataResult:
    """Recent Binance USD-M open interest sampled at the given interval.

    The public endpoint covers the latest month. Use completed intervals and
    keep base-asset quantity separate from USDT notional. No as_of support.
    """
    return _query(
        "open_interest",
        contracts,
        "binance",
        start,
        end,
        interval=interval,
        as_of=as_of,
        allow_partial=allow_partial,
        workers=workers,
    )
