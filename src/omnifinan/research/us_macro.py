"""US cycle and cross-market comparisons on explicit FRED snapshots."""

import re
from datetime import date

import pandas as pd

from .liquidity import _LEGS, _check_lag_weeks, liquidity_comparison, us_liquidity
from .macro import macro_snapshot, rate_spread

_CYCLE = {"FRED:INDPRO": "industrial", "FRED:CPIAUCSL": "cpi"}
_RATES = ("FRED:DGS10", "FRED:DGS2")


def _us_snapshot(frame, series, as_of):
    rows = frame.loc[frame.series_id.isin(series)]
    if set(rows.source) not in ({"fred"}, {"fred_csv"}):
        raise ValueError("Supply one explicit FRED source")
    if (
        "source_id" in rows
        and not rows.source_id.eq(rows.series_id.str.removeprefix("FRED:")).fillna(False).all()
    ):
        raise ValueError("Unexpected FRED source identifier")
    snapshot = macro_snapshot(rows, as_of=as_of)
    cutoff = None
    if not snapshot.empty and rows.source.iloc[0] == "fred":
        cutoff = snapshot.vintage_end.iloc[0]
        snapshot = snapshot.loc[snapshot.observation_date <= cutoff]
    if missing := sorted(set(series) - set(snapshot.series_id)):
        raise ValueError(f"Missing visible observations for {missing}")
    return snapshot, cutoff


def _definitions(rows, *, monthly):
    metadata = {
        "frequency": "Monthly" if monthly else "Daily",
        "seasonal_adjustment": "Seasonally Adjusted" if monthly else "Not Seasonally Adjusted",
    }
    csv = rows.source.iloc[0] == "fred_csv"
    for key, expected in metadata.items():
        column = rows[key]
        if csv:
            column = column.dropna()
        if column.isna().any() or not column.eq(expected).all():
            raise ValueError(f"Unexpected {key}, expected {expected}")
    for series, group in rows.groupby("series_id"):
        units = group.unit
        if csv:
            units = units.dropna()
            if units.empty:
                continue
        if units.isna().any() or units.nunique() != 1:
            raise ValueError(f"Missing or inconsistent unit for {series}")
        # The index base year can change across snapshots, never within a comparison.
        pattern = r"Index \d{4}(-\d{4})?=100" if monthly else "Percent"
        if not re.fullmatch(pattern, str(units.iloc[0])):
            raise ValueError(f"Unexpected unit for {series}")


def us_cycle(
    frame: pd.DataFrame, *, months: int = 3, as_of: str | date | None = None
) -> pd.DataFrame:
    """Compare US industrial production growth and CPI inflation on an exact monthly grid.

    Supply FRED:INDPRO and FRED:CPIAUCSL in their seasonally adjusted index
    levels. Each change_pp is the change in year-over-year growth since exactly
    'months' earlier, in percentage points. Rising and falling describe the
    growth rate, even when negative. These proxies do not date recessions.
    Supply at least 13 + months calendar months. Missing endpoints leave the
    comparison undefined. available_date is the latest vintage needed across
    both comparisons. It carries no intraday release time.
    Recompute each cutoff with versions="all". fred_csv gives latest values only.
    """
    if isinstance(months, bool) or not isinstance(months, int) or months < 1:
        raise ValueError("months must be a positive integer")
    snapshot, cutoff = _us_snapshot(frame, _CYCLE, as_of)
    _definitions(snapshot, monthly=True)
    if snapshot.value.dropna().le(0).any():
        raise ValueError("Expected positive index levels")
    if not snapshot.observation_date.str.endswith("-01").all():
        raise ValueError("Expected monthly observations dated on the first day")
    days = snapshot.observation_date
    grid = pd.date_range(days.min(), days.max(), freq="MS").strftime("%Y-%m-%d")
    out = pd.DataFrame(index=grid)
    out["source"] = snapshot.source.iloc[0]
    out["as_of"] = cutoff
    out["months"] = months
    dates = []
    for series, name in _CYCLE.items():
        rows = snapshot[snapshot.series_id == series].set_index("observation_date").reindex(grid)
        yoy = rows.value.pct_change(12, fill_method=None)
        change = yoy.diff(months) * 100
        out[f"{name}_yoy"] = yoy
        out[f"{name}_change_pp"] = change
        direction = pd.Series("flat", index=grid, dtype="string")
        direction[change > 0] = "rising"
        direction[change < 0] = "falling"
        out[f"{name}_momentum"] = direction.where(change.notna())
        dates.extend(rows.vintage_date.shift(n) for n in (0, 12, months, 12 + months))

    complete = out.industrial_change_pp.notna() & out.cpi_change_pp.notna()
    out["status"] = "ready"
    out.loc[~complete, "status"] = "missing_input"
    out.loc[grid[: 12 + months], "status"] = "warmup"
    latest = pd.concat(dates, axis=1).fillna("").max(axis=1)
    out["available_date"] = latest.where(complete & latest.ne(""))
    return out.rename_axis("observation_date").reset_index()


def us_transmission(
    frame: pd.DataFrame,
    bars: pd.DataFrame,
    *,
    lag_weeks: int = 0,
    as_of: str | date | None = None,
) -> pd.DataFrame:
    """Pair Wednesday US yield and liquidity moves with same-week or later asset returns.

    Supply FRED DGS10, DGS2, WALCL, WDTGAL, RRPONTSYD and daily final bars.
    The macro week ends on observation_date. The one-week fractional return
    ends lag_weeks later on return_date, using the exact Wednesday sessions.
    Yield and curve changes are basis points, liquidity changes billions of USD.
    paired requires all changes and both closes. macro_available_date covers all
    required macro vintages. fred_csv has no vintage dates. With versions="all",
    as_of bounds the macro snapshot and return dates. Revisions can post after
    a matched close. Even a positive lag does not imply tradability or causation.
    """
    _check_lag_weeks(lag_weeks)
    snapshot, _ = _us_snapshot(frame, [*_LEGS, *_RATES], as_of)
    yields = snapshot.loc[snapshot.series_id.isin(_RATES)]
    _definitions(yields, monthly=False)
    spread = rate_spread(yields, *_RATES, unit="Percent").set_index("observation_date")
    weekly = us_liquidity(snapshot).set_index("observation_date")
    rates = spread.reindex(weekly.index)
    weekly["dgs10_change_bps"] = rates.long_value.diff() * 100
    weekly["dgs2_change_bps"] = rates.short_value.diff() * 100
    weekly["spread_bps"] = rates.spread_bps
    weekly["spread_change_bps"] = rates.spread_bps.diff()
    dates = rates[["long_vintage_date", "short_vintage_date"]]
    latest = (
        pd.concat([dates, dates.shift(), weekly.change_available_date], axis=1)
        .fillna("")
        .max(axis=1)
    )
    complete = weekly.change_1w_bn.notna() & weekly.spread_change_bps.notna()
    weekly["macro_available_date"] = latest.where(complete & latest.ne(""))
    paired = liquidity_comparison(weekly.reset_index(), bars, lag_weeks=lag_weeks)
    paired["paired"] &= paired.spread_change_bps.notna()
    return paired
