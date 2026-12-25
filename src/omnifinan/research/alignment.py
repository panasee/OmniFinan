"""Align date-precision macro evidence with market opens without intraday assumptions."""

import numpy as np
import pandas as pd

from ..data.contracts import DataResult
from .macro import _day
from .market import _ordered_bars


def macro_at_open(bars: pd.DataFrame, history: DataResult) -> pd.DataFrame:
    """Attach the newest observed period known before the open's Chicago calendar day.

    Pass a FRED query with versions="all". The value is a level, not a release
    surprise. A missing or expired latest observation never revives an older one.
    This is a conservative research convention, not the actual publication hour.
    """
    if (
        history.meta.get("source") != "fred"
        or history.meta.get("dataset") != "macro"
        or history.meta.get("versions") != "all"
    ):
        raise ValueError("Supply data.macro(..., source='fred', versions='all')")
    data = history.frame
    if not history.coverage or set(history.coverage) != set(data["series_id"]):
        raise ValueError("Every requested series must have vintage evidence")
    # A published null is informative. Authentication, retrieval and other gaps
    # cannot be treated as an observation with a missing value.
    for subject, status in history.coverage.items():
        if not status["complete"] and not status.get("null_observations"):
            raise ValueError(f"Cannot align incomplete series {subject}")
    dates = ["observation_date", "vintage_date", "vintage_end"]
    fields = ["unit", "frequency", "seasonal_adjustment", "value"]
    observations = data[["series_id", *dates, *fields]].copy()
    for col in dates:
        observations[col] = observations[col].map(_day)
    observations["value"] = pd.to_numeric(observations["value"], errors="raise")
    if not np.isfinite(observations["value"].dropna()).all():
        raise ValueError("Expected finite macro observations or published nulls")
    keys = ["series_id", "observation_date"]
    observations = observations.sort_values([*keys, "vintage_date"])
    previous_end = observations.groupby(keys)["vintage_end"].shift()
    if (observations.vintage_end < observations.vintage_date).any() or (
        observations.vintage_date <= previous_end
    ).any():
        raise ValueError("Overlapping or inverted macro vintage intervals")

    times = _ordered_bars(bars, 1)[["instrument_id", "bar_start", "bar_end"]].copy()
    # Subtract a calendar day in wall time, including on DST transitions.
    local = times.bar_start.dt.tz_convert("America/Chicago").dt.tz_localize(None)
    times["macro_cutoff"] = local.dt.normalize() - pd.Timedelta(days=1)
    times = times.sort_values("bar_start")
    results = []
    for series, group in observations.groupby("series_id"):
        # Sorting first by availability, then period, keeps older revisions
        # from displacing newer observations that were already known.
        group = group.copy()
        group["eligible"] = pd.to_datetime(group[["observation_date", "vintage_date"]].max(axis=1))
        group["eligible"] = group["eligible"].astype(times["macro_cutoff"].dtype)
        group = group.sort_values(["eligible", "observation_date", "vintage_date"])
        observed = pd.to_datetime(group.observation_date)
        updates = group.loc[observed == observed.cummax()]
        joined = pd.merge_asof(times, updates, left_on="macro_cutoff", right_on="eligible")
        joined["series_id"] = series
        joined["macro_cutoff"] = joined["macro_cutoff"].dt.strftime("%Y-%m-%d")
        expired = joined.vintage_end < joined.macro_cutoff
        joined["status"] = "visible"
        joined.loc[joined.value.isna(), "status"] = "missing_value"
        joined.loc[joined.eligible.isna(), "status"] = "no_visible_observation"
        joined.loc[expired, "status"] = "outside_vintage"
        joined.loc[expired, fields] = None
        results.append(joined.drop(columns=["eligible", "vintage_end"]))
    return pd.concat(results, ignore_index=True).sort_values(
        ["bar_start", "instrument_id", "series_id"], ignore_index=True
    )
