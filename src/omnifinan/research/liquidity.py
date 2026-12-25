"""A descriptive US liquidity proxy, in billions of dollars, on Wednesday dates."""

from datetime import date

import pandas as pd

from .macro import macro_snapshot
from .market import _ordered_bars

# Native FRED definitions, also used for the explicit, metadata-free CSV feed.
_WEEKLY = ("Millions of U.S. Dollars", "Weekly, As of Wednesday", 1_000)
_LEGS = {
    "FRED:WALCL": _WEEKLY,
    "FRED:WDTGAL": _WEEKLY,
    "FRED:RRPONTSYD": ("Billions of US Dollars", "Daily", 1),
}


def us_liquidity(frame: pd.DataFrame, *, as_of: str | date | None = None) -> pd.DataFrame:
    """WALCL minus WDTGAL minus RRPONTSYD on exact Wednesday observations.

    Supply data.macro(...).frame for these three series. FRED versions="all"
    permits a snapshot at a given date; recompute at each historical cutoff.
    Dates of availability describe the selected versions, not release times.
    Explicit fred_csv inputs give a latest view only, with units from _LEGS.
    Missing legs invalidate the level and both adjacent weekly differences.
    """
    selected = frame.loc[frame.series_id.isin(_LEGS)]
    if set(selected.series_id) != set(_LEGS):
        raise ValueError("Supply WALCL, WDTGAL (not the WTREGEN weekly average) and RRPONTSYD")
    if set(selected.source) not in ({"fred"}, {"fred_csv"}):
        raise ValueError("Supply a single explicit FRED source, fred or fred_csv")
    if (
        "source_id" in selected
        and not selected.source_id.eq(selected.series_id.str.removeprefix("FRED:")).all()
    ):
        raise ValueError("Source identifier differs from the requested FRED series")
    source = selected.source.iloc[0]
    snapshot = macro_snapshot(selected, as_of=as_of)
    if snapshot.empty:
        raise ValueError("No visible liquidity observations")
    if source == "fred":
        # macro_snapshot clips every surviving interval to the chosen cutoff.
        cutoff = snapshot.vintage_end.iloc[0]
        snapshot = snapshot.loc[snapshot.observation_date <= cutoff]
    else:
        cutoff = None

    if snapshot.empty:
        raise ValueError("No visible liquidity observations")
    days = snapshot.observation_date
    weeks = pd.date_range(days.min(), days.max(), freq="W-WED")
    if weeks.empty:
        raise ValueError("No Wednesday in the supplied observation window")
    out = pd.DataFrame(index=weeks.strftime("%Y-%m-%d"))
    vintages = []
    for series, (unit, frequency, divisor) in _LEGS.items():
        rows = snapshot.loc[snapshot.series_id == series].set_index("observation_date")
        for field, expected in (
            ("unit", unit),
            ("frequency", frequency),
            ("seasonal_adjustment", "Not Seasonally Adjusted"),
        ):
            supplied = rows[field]
            if (source == "fred" and supplied.isna().any()) or not supplied.dropna().eq(
                expected
            ).all():
                raise ValueError(f"Unexpected {field} for {series}, expected {expected}")
        prefix = series.removeprefix("FRED:").lower()
        out[f"{prefix}_bn"] = rows.value / divisor
        column = f"{prefix}_vintage_date"
        out[column] = rows.vintage_date.astype("string")
        vintages.append(column)

    out["source"] = source
    out["as_of"] = cutoff
    out["liquidity_bn"] = out.walcl_bn - out.wdtgal_bn - out.rrpontsyd_bn
    out["change_1w_bn"] = out.liquidity_bn.diff()
    # A revised prior level may be published later than the current observation.
    dates = out[vintages].fillna("").max(axis=1).where(out.liquidity_bn.notna())
    pair_dates = pd.concat([dates, dates.shift()], axis=1).fillna("").max(axis=1)
    out["available_date"] = dates.where(dates != "")
    out["change_available_date"] = pair_dates.where((pair_dates != "") & out.change_1w_bn.notna())
    return out.rename_axis("observation_date").reset_index()


def _check_lag_weeks(lag_weeks):
    if isinstance(lag_weeks, bool) or not isinstance(lag_weeks, int) or lag_weeks < 0:
        raise ValueError("lag_weeks must be a nonnegative integer")


def liquidity_comparison(
    liquidity: pd.DataFrame, bars: pd.DataFrame, *, lag_weeks: int | None = None
) -> pd.DataFrame:
    """Pair changes from us_liquidity with same-week or later one-week close returns.

    Omit lag_weeks for the original same-week columns. An explicit nonnegative
    lag adds lag_weeks and return_date. The fractional return ends that many
    calendar weeks after observation_date and starts exactly one week earlier.
    The snapshot's as_of bounds return dates when present. Missing endpoints
    leave the row unpaired. No Treasury yield series are required.

    These are descriptive pairs, not signals. Wednesday versions can post after
    either close. The US regular session and UTC crypto day have different end
    instants. No previous-session substitution is made on holidays.
    """
    if liquidity.empty or liquidity.observation_date.duplicated().any():
        raise ValueError("Supply a single weekly liquidity snapshot")
    if liquidity.as_of.nunique(dropna=False) != 1 or liquidity.source.nunique() != 1:
        raise ValueError("Cannot combine different liquidity snapshots")
    end_date = "observation_date"
    if lag_weeks is not None:
        _check_lag_weeks(lag_weeks)
        ends = pd.to_datetime(liquidity.observation_date) + pd.Timedelta(weeks=lag_weeks)
        liquidity = liquidity.assign(lag_weeks=lag_weeks, return_date=ends.dt.strftime("%Y-%m-%d"))
        end_date = "return_date"
        cutoff = liquidity.as_of.iloc[0]
        if pd.notna(cutoff):
            liquidity = liquidity.loc[liquidity.return_date <= cutoff]
            if liquidity.empty:
                raise ValueError("No return dates within the requested cutoff")
    daily = _ordered_bars(bars, 1)
    if (
        not daily.interval.eq("1d").all()
        or daily.duplicated(["instrument_id", "session_date"]).any()
    ):
        raise ValueError("Supply one daily close per instrument and session date")
    if (
        daily.currency.isna().any()
        or (daily.groupby("instrument_id").currency.nunique() != 1).any()
    ):
        raise ValueError("Expected one quote currency per instrument")
    days = pd.to_datetime(liquidity[end_date])
    prior = (days - pd.Timedelta(weeks=1)).dt.strftime("%Y-%m-%d")
    paired = []
    for symbol, group in daily.groupby("instrument_id"):
        indexed = group.set_index("session_date")
        out = liquidity.copy()
        out["instrument_id"] = symbol
        out["currency"] = group.currency.iloc[0]
        out["price_basis"] = group.price_basis.iloc[0]
        out["bar_end"] = out[end_date].map(indexed.bar_end)
        out["prior_bar_end"] = prior.map(indexed.bar_end)
        out["close"] = out[end_date].map(indexed.close)
        out["prior_close"] = prior.map(indexed.close)
        out["asset_return_1w"] = out.close / out.prior_close - 1
        out["paired"] = out.asset_return_1w.notna() & out.change_1w_bn.notna()
        paired.append(out)
    return pd.concat(paired, ignore_index=True)
