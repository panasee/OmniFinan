"""Descriptive return correlations on exact, independently verifiable UTC closes."""

from collections.abc import Sequence
from itertools import combinations

import numpy as np
import pandas as pd

from ..data.providers import binance, us_market
from .market import _ordered_bars


def _crypto_step(frame: pd.DataFrame, alignment: str) -> pd.Timedelta:
    interval = frame["interval"].iloc[0]
    if interval not in binance.BAR_INTERVALS or not frame.currency.eq("USDT").all():
        raise ValueError("Expected Binance USDT bars on a supported interval")
    if not frame.price_basis.isin(["trade", "mark", "index"]).all():
        raise ValueError("Expected Binance trade, mark or index prices")
    if alignment == "us_close" and (interval != "1h" or not frame.price_basis.eq("trade").all()):
        raise ValueError("us_close requires 1h Binance trade bars")
    step = pd.Timedelta(interval.replace("d", "D"))
    duration = frame.bar_end - frame.bar_start
    if not duration.eq(step).all() or not frame.bar_end.dt.floor(step).eq(frame.bar_end).all():
        raise ValueError("Binance timestamps do not match the UTC interval grid")
    return step


def _axis(frame: pd.DataFrame, alignment: str) -> tuple[pd.DatetimeIndex, str]:
    sources = set(frame.source)
    supported = {"yahoo", "binance"}
    if alignment == "same_market":
        if len(sources) != 1 or not sources <= supported:
            raise ValueError("Use one market or explicitly request alignment='us_close'")
    elif alignment != "us_close" or sources != supported:
        raise ValueError("Expected same_market or us_close with both Yahoo and Binance")
    for key in ("interval", "price_basis", "currency"):
        if frame.groupby("source", observed=True)[key].nunique().gt(1).any():
            raise ValueError(f"Expected one {key} per market")

    # Use the union's boundaries. An inner join would discard missing endpoints.
    first, last = frame.bar_end.min(), frame.bar_end.max()
    if "binance" in sources:
        crypto = frame.loc[frame.source == "binance"]
        step = _crypto_step(crypto, alignment)
        if "yahoo" not in sources:
            return pd.date_range(first, last, freq=step), crypto.interval.iloc[0]

    us = frame.loc[frame.source == "yahoo"]
    if not us.interval.eq("1d").all() or not us.currency.eq("USD").all():
        raise ValueError("Expected Yahoo daily US bars in USD")
    if not us.price_basis.isin(["split_adjusted", "dividend_adjusted"]).all():
        raise ValueError("Expected Yahoo split_adjusted or dividend_adjusted prices")
    sessions = us_market.schedule(first.normalize(), last.normalize() + pd.Timedelta(days=1))
    closes = sessions.set_index("market_open")["market_close"]
    if not us.bar_start.map(closes).eq(us.bar_end).all():
        raise ValueError("Yahoo timestamps do not match regular US sessions")
    return pd.DatetimeIndex(closes[closes.between(first, last)]), "us_session"


def _constant(values: np.ndarray) -> bool:
    # Equal gross returns can differ by one rounding step after price division.
    return np.ptp(values) <= np.spacing(max(1.0, (values + 1).max()))


def _measure(
    reference: np.ndarray, instrument: np.ndarray, axis: pd.DatetimeIndex, lag: int, minimum: int
) -> dict:
    possible = max(0, len(axis) - 1 - abs(lag))
    # Shift positions on the full calendar before excluding unavailable returns.
    positions = np.arange(possible)
    left = positions + max(0, -lag)
    right = positions + max(0, lag)
    x, y = reference[left], instrument[right]
    valid = np.isfinite(x) & np.isfinite(y)
    count = int(valid.sum())
    result = dict(
        lag=lag,
        expected_pairs=possible,
        n_pairs=count,
        missing_pairs=possible - count,
        reference_missing=int(np.isnan(x).sum()),
        instrument_missing=int(np.isnan(y).sum()),
        correlation=np.nan,
    )
    for label, locations in (("reference", left[valid]), ("instrument", right[valid])):
        result[f"{label}_start"] = axis[locations[0]] if count else pd.NaT
        result[f"{label}_end"] = axis[locations[-1] + 1] if count else pd.NaT
    if count < minimum:
        result["status"] = "insufficient"
    elif _constant(x[valid]) or _constant(y[valid]):
        result["status"] = "constant"
    else:
        result["correlation"] = np.corrcoef(x[valid], y[valid])[0, 1]
        result["status"] = "complete" if count == possible else "incomplete"
    return result


def lead_lag(
    bars: pd.DataFrame,
    *,
    reference: str | None = None,
    lags: Sequence[int] = (-1, 0, 1),
    alignment: str = "same_market",
    min_pairs: int = 3,
) -> pd.DataFrame:
    """Compare simple close returns using corr(reference[t], instrument[t + lag]).

    Positive lag places the reference return earlier. Zero compares simultaneous
    return intervals. Negative lag puts the other return earlier. Results describe
    the whole sample through axis_end and give no signal at the earlier timestamp.
    Without a reference, each pair appears once in identifier order.

    Supply final data.bars frames. same_market uses one price basis and cadence
    on regular US sessions or the Binance UTC grid. For mixed markets concatenate
    Yahoo daily and Binance hourly trade bars and request us_close. Both series
    then sample the exact US close including early closes and daylight saving.
    Lag units are US sessions, including for crypto pairs on this axis. Friday
    to Monday is one close-to-close return. USD and USDT are kept in their own
    quote units. No price conversion, date-label matching or filling occurs.

    The common axis spans the earliest to latest supplied close. An absent
    anchor invalidates both adjacent returns. Shifts precede pairwise deletion.
    missing_pairs counts the union of reference_missing and instrument_missing.
    Each leg's start and end are the first used return's opening endpoint and
    last used return's closing endpoint in UTC. Status is incomplete when gaps
    remain in an otherwise estimable sample. Correlation is null for insufficient
    paired returns or a constant leg. Use source coverage to check outer limits
    absent from every input and interpret publication or revision constraints.
    """
    if (
        not isinstance(lags, Sequence)
        or not lags
        or any(isinstance(lag, bool) or not isinstance(lag, (int, np.integer)) for lag in lags)
    ):
        raise ValueError("lags must be a nonempty sequence of integers")
    if len(lags) != len(set(lags)):
        raise ValueError("lags must be unique")
    if (
        isinstance(min_pairs, bool)
        or not isinstance(min_pairs, (int, np.integer))
        or min_pairs <= 1
    ):
        raise ValueError("min_pairs must be an integer of at least two")
    if missing := {"source", "currency", "interval"}.difference(bars.columns):
        raise ValueError(f"Missing bar metadata: {sorted(missing)}")
    frame = _ordered_bars(bars, 1)
    ids = sorted(frame.instrument_id.unique())
    if len(ids) <= 1 or (reference is not None and reference not in ids):
        raise ValueError("Supply at least two instruments including the requested reference")
    axis, unit = _axis(frame, alignment)
    sampled = frame.loc[frame.bar_end.isin(axis)]
    prices = sampled.pivot(index="bar_end", columns="instrument_id", values="close")
    prices = prices.reindex(index=axis, columns=ids)
    changes = prices.astype(float).pct_change(fill_method=None).iloc[1:]
    if np.isinf(changes.to_numpy()).any():
        raise ValueError("Non-finite close return")
    info = frame.drop_duplicates("instrument_id").set_index("instrument_id")
    pairs = (
        combinations(ids, 2)
        if reference is None
        else ((reference, other) for other in ids if other != reference)
    )
    rows = []
    for ref, other in pairs:
        context = dict(
            reference=ref,
            instrument_id=other,
            alignment=alignment,
            lag_unit=unit,
            axis_start=axis[0],
            axis_end=axis[-1],
        )
        for key in ("currency", "price_basis", "interval"):
            context[f"reference_{key}"] = info.at[ref, key]
            context[key] = info.at[other, key]
        for lag in lags:
            stats = _measure(
                changes[ref].to_numpy(), changes[other].to_numpy(), axis, int(lag), min_pairs
            )
            rows.append({**context, **stats})
    return pd.DataFrame(rows)
