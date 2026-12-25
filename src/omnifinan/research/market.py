"""Deterministic comparisons on complete data.bars(...).frame inputs.

Call DataResult.require_complete() first. These routines count observed bars,
not calendar days, and cannot infer gaps shared by every input instrument.
Returns are simple fractions in the supplied price basis, before costs.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _ordered_bars(bars: pd.DataFrame, periods: int) -> pd.DataFrame:
    if isinstance(periods, bool) or not isinstance(periods, (int, np.integer)) or periods < 1:
        raise ValueError("periods must be a positive integer")
    if not bars.columns.is_unique:
        raise ValueError("Expected unique bar column names")
    required = {"instrument_id", "bar_start", "bar_end", "close", "is_final", "price_basis"}
    if missing := required.difference(bars.columns):
        raise ValueError(f"Missing bar columns: {sorted(missing)}")
    if bars.empty or bars["instrument_id"].isna().any() or bars["instrument_id"].eq("").any():
        raise ValueError("Expected a non-empty set of identified instruments")
    final = bars["is_final"]
    if not pd.api.types.is_bool_dtype(final) or final.isna().any() or not final.all():
        raise ValueError("Only final bars can be used for research")
    out = bars.copy()
    for field in ("bar_start", "bar_end"):
        values = pd.to_datetime(out[field], errors="raise")
        if values.dt.tz is None or values.isna().any():
            raise ValueError(f"{field} must contain timezone-aware timestamps")
        out[field] = values.dt.tz_convert("UTC")
    if (out["bar_start"] >= out["bar_end"]).any():
        raise ValueError("bar_end must be later than bar_start")
    out = out.sort_values(["instrument_id", "bar_start"])
    groups = out.groupby("instrument_id", observed=True)
    if (out["bar_start"] < groups["bar_end"].shift()).any():
        raise ValueError("Duplicate or overlapping bars for an instrument")
    for field in ("price_basis", "source", "currency", "interval"):
        if field in out and (
            out[field].isna().any()
            or out[field].eq("").any()
            or groups[field].nunique().gt(1).any()
        ):
            raise ValueError(f"Expected one {field.replace('_', ' ')} per instrument")
    if pd.api.types.is_bool_dtype(out["close"]):
        raise ValueError("Close prices must be numeric, not boolean")
    close = pd.to_numeric(out["close"], errors="raise")
    if close.isna().any() or not np.isfinite(close).all() or (close <= 0).any():
        raise ValueError("Close prices must be finite and positive")
    out["close"] = close
    return out


def _price_change(current, prior):
    # Avoid subtracting one from a rounded gross ratio at exact thresholds
    # (e.g. 120 / 100 - 1 < 0.2). Cast before subtraction for unsigned prices.
    base = prior.astype(float)
    return (current.astype(float) - base) / base


def returns(bars: pd.DataFrame, periods: int = 20) -> pd.DataFrame:
    """Return rolling N-bar close changes, retaining N warm-up rows per instrument."""
    out = _ordered_bars(bars, periods)
    periods = int(periods)
    prices = out.groupby("instrument_id", observed=True)["close"]
    if (prices.size() <= periods).any():
        raise ValueError(f"Each instrument needs at least {periods + 1} bars")
    out[f"ret_{periods}"] = _price_change(out["close"], prices.shift(periods))
    return out[["instrument_id", "bar_end", "close", f"ret_{periods}"]].reset_index(drop=True)


def _aligned_returns(bars: pd.DataFrame, periods: int) -> pd.DataFrame:
    changes = returns(bars, periods)
    if bars["price_basis"].nunique() != 1:
        raise ValueError("Comparison requires one price basis")
    panel = changes.pivot(index="bar_end", columns="instrument_id", values=f"ret_{periods}")
    if panel.size != len(changes):
        raise ValueError("Comparison requires aligned bar ends for every instrument")
    return panel.iloc[periods:]


def relative_strength(bars: pd.DataFrame, benchmark: str, periods: int = 20) -> pd.DataFrame:
    """Rank the latest aligned N-bar return minus the supplied benchmark return."""
    latest = _aligned_returns(bars, periods).iloc[-1]
    if benchmark not in latest.index or len(latest) < 2:
        raise ValueError("Include the benchmark and at least one comparison instrument")
    out = latest.drop(benchmark).to_frame(name=f"ret_{periods}")
    out["bar_end"] = latest.name
    out["benchmark_return"] = latest.at[benchmark]
    out["excess_return"] = out[f"ret_{periods}"] - out["benchmark_return"]
    out["rank"] = out["excess_return"].rank(method="min", ascending=False).astype(int)
    return out.reset_index().sort_values(["rank", "instrument_id"], ignore_index=True)


def breadth(bars: pd.DataFrame, periods: int = 20) -> pd.DataFrame:
    """Count positive, flat and negative N-bar returns for the supplied universe."""
    panel = _aligned_returns(bars, periods)
    out = pd.DataFrame(
        {
            "advances": (panel > 0).sum(axis=1),
            "unchanged": (panel == 0).sum(axis=1),
            "declines": (panel < 0).sum(axis=1),
            "universe_size": len(panel.columns),
        }
    )
    out["advance_fraction"] = out["advances"] / out["universe_size"]
    return out.reset_index()


def event_returns(
    bars: pd.DataFrame, event_at: str | pd.Timestamp, periods: int = 1
) -> pd.DataFrame:
    """First eligible open at or after release to the Nth bar close, by instrument.

    Supply the actual release time with offset and data spanning the event.
    This is a forward label, never a contemporaneous signal.
    """
    event = _event_time(event_at)
    out = _ordered_bars(bars, periods)
    records = []
    for symbol, group in out.groupby("instrument_id", observed=True):
        row = _event_window(group, event, periods)
        status = row.pop("status")
        if status == "missing_pre_event":
            raise ValueError(f"Include a pre-event bar to verify coverage for {symbol}")
        if status == "missing_post_event":
            raise ValueError(f"Insufficient post-event bars for {symbol}")
        records.append(row)
    return pd.DataFrame(records)


def _event_time(value) -> pd.Timestamp:
    event = pd.Timestamp(value)
    if pd.isna(event) or event.tzinfo is None:
        raise ValueError("event_at must be timezone-aware")
    return event.tz_convert("UTC")


def _event_window(group, event, periods):
    symbol = group["instrument_id"].iloc[0]
    row = dict(
        instrument_id=symbol,
        event_at=event,
        entry_at=pd.NaT,
        exit_at=pd.NaT,
        entry_price=np.nan,
        exit_price=np.nan,
        forward_return=np.nan,
    )
    if group["bar_start"].iloc[0] > event:
        return dict(row, status="missing_pre_event")
    start = int(group["bar_start"].searchsorted(event))
    stop = start + int(periods)
    if stop > len(group):
        return dict(row, status="missing_post_event")
    first, last = group.iloc[start], group.iloc[stop - 1]
    price = first["open"]
    if pd.isna(price) or not np.isfinite(price) or price <= 0:
        raise ValueError(f"Invalid entry price for {symbol}")
    row.update(
        entry_at=first["bar_start"],
        exit_at=last["bar_end"],
        entry_price=price,
        exit_price=last["close"],
        forward_return=last["close"] / price - 1,
        status="complete",
    )
    return row


def event_study(
    bars: pd.DataFrame,
    events: pd.DataFrame,
    *,
    time_col: str,
    periods: int = 1,
    benchmark: str | None = None,
) -> pd.DataFrame:
    """Measure each supplied event against every instrument, using the first eligible open.

    Use published_at for headlines, accepted_at for SEC filings, or event_at for
    independently timestamped releases. Provide a unique source_id for each event.
    Use complete bars. Boundary gaps stay visible. Windows may overlap.
    """
    if time_col not in {"published_at", "accepted_at", "event_at"}:
        raise ValueError("Use published_at, accepted_at or event_at with an explicit offset")
    if events.empty or events["source_id"].isna().any() or events["source_id"].duplicated().any():
        raise ValueError("Supply events with distinct non-null source_id values")
    out = _ordered_bars(bars, periods)
    groups = {key: rows for key, rows in out.groupby("instrument_id", observed=True)}
    if benchmark is not None:
        if benchmark not in groups or len(groups) < 2:
            raise ValueError("Include the benchmark and at least one comparison instrument")
        for field in ("price_basis", "currency", "interval"):
            if out[field].isna().any() or out[field].nunique() != 1:
                raise ValueError(f"Benchmark comparison requires one {field}")
        if not out.groupby(["bar_start", "bar_end"]).size().eq(len(groups)).all():
            raise ValueError("Benchmark comparison requires identical trading sessions")

    fields = ["source_id", "source", "instrument_id", "title", "url", "form", "issuer_id"]
    metadata = events[[key for key in fields if key in events]].rename(
        columns={"instrument_id": "event_subject", "source": "event_source"}
    )
    records = []
    for meta, stamp in zip(metadata.to_dict("records"), events[time_col], strict=True):
        event = _event_time(stamp)
        if benchmark is not None:
            base = _event_window(groups[benchmark], event, periods)["forward_return"]
        for symbol, group in groups.items():
            if symbol == benchmark:
                continue
            row = _event_window(group, event, periods)
            if benchmark is not None:
                row.update(
                    benchmark=benchmark,
                    benchmark_return=base,
                    excess_return=row["forward_return"] - base,
                )
            records.append({**meta, **row})
    result = pd.DataFrame(records).sort_values(["event_at", "instrument_id"], ignore_index=True)
    # Fixed-length windows are monotone within an instrument. Mark both sides
    # of each overlap so related releases are not counted as independent trials.
    windows = result.groupby("instrument_id")
    result["overlaps"] = (
        (
            result["entry_at"].lt(windows["exit_at"].shift())
            | result["exit_at"].gt(windows["entry_at"].shift(-1))
        )
        .astype("boolean")
        .where(result["status"].eq("complete"))
    )
    return result
