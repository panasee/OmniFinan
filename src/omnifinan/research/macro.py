"""Pure calendar comparisons on data.macro(...).frame.

For historical signals, supply versions="all" and recompute each snapshot at its
decision date. Observation dates are not publication dates.
"""

from datetime import date, datetime

import numpy as np
import pandas as pd

_KEY = ["series_id", "observation_date"]
_RATE_SCALE = {"percent": 100, "basis points": 1, "fraction": 10_000}


def _day(value: str | date) -> str:
    if isinstance(value, datetime):
        raise ValueError("FRED supports date-only cutoffs")
    if isinstance(value, date):
        return value.isoformat()
    if not isinstance(value, str) or len(value) != len("YYYY-MM-DD"):
        raise ValueError("FRED requires a date-only YYYY-MM-DD value")
    return date.fromisoformat(value).isoformat()


def macro_snapshot(frame: pd.DataFrame, *, as_of: str | date | None = None) -> pd.DataFrame:
    """Select exactly the rows whose inclusive FRED vintage intervals cover as_of.

    Omit as_of to use the maximum vintage_end across the supplied history. A series
    ending before that cutoff cannot substantiate the snapshot. Unversioned CSV
    is accepted only as a latest view. Missing observations stay missing.
    A published forecast may refer to a future observation period. For realized
    data, filter observation dates separately and verify the series definition.
    """
    if frame.empty or frame["series_id"].isna().any():
        raise ValueError("Supply nonempty, identified macro observations")
    out = frame.copy()
    out["observation_date"] = out["observation_date"].map(_day)
    vintages = out[["vintage_date", "vintage_end"]]
    if vintages.isna().all().all():
        if as_of is not None or ("source" in out and not out.source.eq("fred_csv").all()):
            raise ValueError("Historical analysis requires vintage dates, unavailable on fred_csv")
    else:
        if vintages.isna().any().any() or ("source" in out and out.source.eq("fred_csv").any()):
            raise ValueError("Do not mix versioned and unversioned observations")
        for column in vintages:
            out[column] = out[column].map(_day)
        if (out.vintage_date > out.vintage_end).any():
            raise ValueError("Inverted vintage interval")
        cutoff = _day(as_of) if as_of is not None else out.vintage_end.max()
        if (out.groupby("series_id")["vintage_end"].max() < cutoff).any():
            raise ValueError("Requested cutoff exceeds the vintage history of a series")
        out = out.loc[(out.vintage_date <= cutoff) & (out.vintage_end >= cutoff)].copy()
        # Do not reveal when a still-active vintage will be superseded.
        out["vintage_end"] = cutoff
    if out.duplicated(_KEY).any():
        raise ValueError("Multiple active versions for one series and observation date")
    out["value"] = pd.to_numeric(out["value"], errors="raise").astype(float)
    if not np.isfinite(out["value"].dropna()).all():
        raise ValueError("Macro values must be finite or missing")
    return out.sort_values(_KEY, ignore_index=True)


def _metadata(frame: pd.DataFrame, *, unit: str | None, frequency: str | None = None) -> None:
    """Complete absent CSV metadata without overriding provider definitions."""
    for field, supplied in (("frequency", frequency), ("unit", unit)):
        if supplied is not None:
            if not supplied.strip() or not frame[field].dropna().eq(supplied).all():
                raise ValueError(f"Invalid or conflicting {field}")
            frame[field] = supplied
    if frame["unit"].isna().any():
        raise ValueError("Supply an explicit unit for fred_csv")
    for field in ("unit", "frequency", "seasonal_adjustment"):
        if (frame.groupby("series_id")[field].nunique(dropna=False) > 1).any():
            raise ValueError(f"Cannot compare observations across a change in {field}")


def macro_changes(
    frame: pd.DataFrame,
    *,
    as_of: str | date | None = None,
    frequency: str | None = None,
    unit: str | None = None,
) -> pd.DataFrame:
    """Return fractional yoy and mom (Monthly) or qoq (Quarterly) and native-unit *_diff.

    A 4 to 5 percent move gives a 0.25 relative change and a 1 percentage-point
    difference. Missing calendar periods never borrow from adjacent rows. Zero
    bases permit only the difference. Supply frequency and unit for fred_csv.
    """
    snapshot = macro_snapshot(frame, as_of=as_of)
    _metadata(snapshot, unit=unit, frequency=frequency)
    if not snapshot["frequency"].isin(["Monthly", "Quarterly"]).all():
        raise ValueError("Specify frequency='Monthly' or 'Quarterly'")
    for label in ("yoy", "mom", "qoq"):
        snapshot[label] = snapshot[f"{label}_diff"] = np.nan
    for _, group in snapshot.groupby("series_id"):
        monthly = group["frequency"].iloc[0] == "Monthly"
        periods = pd.PeriodIndex(group["observation_date"], freq="M" if monthly else "Q")
        if periods.has_duplicates:
            raise ValueError("More than one observation per calendar period")
        current = group["value"].set_axis(periods)
        lags = {"yoy": 12, "mom": 1} if monthly else {"yoy": 4, "qoq": 1}
        for label, lag in lags.items():
            prior = current.reindex(periods - lag).set_axis(periods)
            change = current - prior
            snapshot.loc[group.index, label] = (change / prior.where(prior != 0)).to_numpy()
            snapshot.loc[group.index, f"{label}_diff"] = change.to_numpy()
    return snapshot


def rate_spread(
    frame: pd.DataFrame,
    long_id: str,
    short_id: str,
    *,
    as_of: str | date | None = None,
    unit: str | None = None,
) -> pd.DataFrame:
    """Long rate minus short rate in basis points, on exact observation dates.

    Values retain original units on each leg. Accept Percent, Fraction or Basis
    Points. Days missing one side stay visible with a null spread.
    """
    if long_id == short_id:
        raise ValueError("Supply two different series")
    subset = frame.loc[frame.series_id.isin([long_id, short_id])]
    snapshot = macro_snapshot(subset, as_of=as_of)
    _metadata(snapshot, unit=unit)
    if set(snapshot["series_id"]) != {long_id, short_id}:
        raise ValueError("Both series must have visible observations")
    for field in ("frequency", "seasonal_adjustment"):
        if snapshot[field].nunique(dropna=False) != 1:
            raise ValueError(f"Rate series differ in {field}")
    scales = snapshot["unit"].str.lower().map(_RATE_SCALE)
    if scales.isna().any():
        raise ValueError("Rate unit must be Percent, Fraction or Basis Points")
    snapshot["bps"] = snapshot["value"] * scales
    legs = []
    for name, series in (("long", long_id), ("short", short_id)):
        leg = snapshot.loc[snapshot.series_id == series].set_index("observation_date")
        fields = ["value", "unit", "vintage_date", "vintage_end", "bps"]
        legs.append(leg[fields].add_prefix(f"{name}_"))
    if legs[0].index.intersection(legs[1].index).empty:
        raise ValueError("Rate series have no common observation dates")
    out = pd.concat(legs, axis=1).sort_index()
    out["long_id"], out["short_id"] = long_id, short_id
    out["spread_bps"] = out.pop("long_bps") - out.pop("short_bps")
    return out.reset_index()
