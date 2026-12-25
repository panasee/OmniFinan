"""Descriptive Binance research on complete, observed frames, without publication-time claims.

Each percentile compares a value to the previous window observations for that
contract. Ties count half, so a constant series has a percentile of 0.5.
Warm-up ranks are missing. No function joins to later observations.
"""

import re

import numpy as np
import pandas as pd

from .market import _ordered_bars


def _validate_market(frame: pd.DataFrame, field: str, *, spot_allowed: bool = False) -> None:
    if frame.empty or not frame["source"].isin(["binance"]).all():
        raise ValueError("Expected nonempty Binance observations")
    pair = frame["source_id"]
    if not pair.isin(["BTCUSDT", "ETHUSDT"]).all():
        raise ValueError("Expected BTCUSDT or ETHUSDT")
    base = pair.str[:3]
    expected = frame["instrument_id"] == "BINANCE:PERP:" + base + "/USDT:USDT"
    if spot_allowed:
        expected |= frame["instrument_id"] == "BINANCE:SPOT:" + base + "/USDT"
    if not expected.fillna(False).all():
        raise ValueError("Unexpected instrument, product or settlement asset for source_id")
    if "fetched_at" in frame:
        fetched = pd.to_datetime(frame["fetched_at"], errors="raise")
        if fetched.dt.tz is None or fetched.isna().any() or fetched.lt(frame[field]).any():
            raise ValueError(f"Expected timezone-aware fetched_at at or after {field}")


def _observations(frame: pd.DataFrame, field: str, window: int) -> pd.DataFrame:
    if isinstance(window, bool) or not isinstance(window, (int, np.integer)) or window < 1:
        raise ValueError("window must be a positive integer")
    out = frame.copy()
    times = pd.to_datetime(out[field], errors="raise")
    if times.dt.tz is None or times.isna().any():
        raise ValueError(f"{field} requires timezone-aware timestamps")
    out[field] = times.dt.tz_convert("UTC")
    _validate_market(out, field)
    if out.duplicated(["instrument_id", field]).any():
        raise ValueError(f"Duplicate {field} for an instrument")
    return out.sort_values(["instrument_id", field], ignore_index=True)


def _check_grid(frame: pd.DataFrame, field: str) -> pd.Timedelta:
    intervals = frame["interval"].unique()
    if len(intervals) != 1 or not re.fullmatch(r"[1-9]\d*[mhd]", str(intervals[0])):
        raise ValueError("Expected one fixed Binance interval")
    step = pd.Timedelta(intervals[0].replace("d", "D"))
    if not frame[field].dt.floor(step).eq(frame[field]).all():
        raise ValueError(f"{field} is off the UTC interval grid")
    if frame.groupby("instrument_id")[field].diff().dropna().ne(step).any():
        raise ValueError(f"Gap in {field} observations")
    return step


def _numeric(values: pd.Series) -> pd.Series:
    # to_numeric would silently turn timestamps and mixed-in booleans into amounts.
    if values.dtype.kind in "bMm" or (
        values.dtype.kind == "O" and any(isinstance(x, (bool, np.bool_)) for x in values)
    ):
        raise ValueError(f"Expected numeric {values.name}")
    return pd.to_numeric(values, errors="raise")


def _percentile(frame: pd.DataFrame, field: str, window: int) -> pd.Series:
    window = int(window)  # Add the current row without overflowing a NumPy integer.
    # Average one-based rank minus the current row leaves only prior comparisons.
    rank = frame.groupby("instrument_id")[field].transform(
        lambda values: values.rolling(window + 1).rank(method="average")
    )
    return (rank - 1) / window


def perp_basis(bars: pd.DataFrame, *, window: int = 30) -> pd.DataFrame:
    """Match completed spot/perpetual trade candles one-to-one. Basis = perp / spot - 1."""
    out = _ordered_bars(bars, window).reset_index(drop=True)
    _validate_market(out, "bar_end", spot_allowed=True)
    if not out["price_basis"].isin(["trade"]).all() or not out["currency"].isin(["USDT"]).all():
        raise ValueError("Basis requires USDT trade prices")
    step = _check_grid(out, "bar_start")
    if not (out["bar_end"] - out["bar_start"]).eq(step).all():
        raise ValueError("Bar boundaries do not match the interval")
    keys = ["source_id", "bar_start", "bar_end"]
    spot = out["instrument_id"].str.startswith("BINANCE:SPOT:")
    quotes = out.loc[spot, [*keys, "instrument_id", "close"]].rename(
        columns={"instrument_id": "spot_id", "close": "spot_close"}
    )
    perps = out.loc[~spot, [*keys, "instrument_id", "interval", "currency", "close"]].rename(
        columns={"close": "perp_close"}
    )
    result = perps.merge(quotes, on=keys, how="outer", validate="one_to_one")
    if result[["spot_close", "perp_close"]].isna().any().any():
        raise ValueError("Spot and perpetual observations must have identical symbols and times")
    result = result.sort_values(["instrument_id", "bar_end"], ignore_index=True)
    result["basis_decimal"] = result["perp_close"] / result["spot_close"] - 1
    result["basis_bps"] = result["basis_decimal"] * 10_000
    result["basis_percentile"] = _percentile(result, "basis_decimal", window)
    return result


def funding_history(
    funding: pd.DataFrame, *, window: int = 30, max_gap: str | pd.Timedelta | None = None
) -> pd.DataFrame:
    """Keep actual settlement events, without filling or annualizing irregular intervals.

    The input has no expected schedule. Pass a verified maximum elapsed duration
    (e.g. '9h') to reject suspicious internal gaps. Include source timestamp jitter.
    """
    out = _observations(funding, "settled_at", window)
    if not out["settlement_currency"].isin(["USDT"]).all():
        raise ValueError("Expected USDT settlement currency")
    rate = _numeric(out["rate_decimal"])
    if rate.isna().any() or not np.isfinite(rate).all():
        raise ValueError("Expected finite settled rates")
    elapsed = out.groupby("instrument_id")["settled_at"].diff()
    if max_gap is not None:
        limit = pd.Timedelta(max_gap)
        if pd.isna(limit) or limit <= pd.Timedelta(0):
            raise ValueError("max_gap must be a positive duration")
        if elapsed.gt(limit).any():
            raise ValueError("Settlement interval exceeds max_gap")
    out["elapsed_hours"] = elapsed / pd.Timedelta(hours=1)
    out["rate_decimal"] = rate
    out["rate_bps"] = rate * 10_000
    out["rate_percentile"] = _percentile(out, "rate_decimal", window)
    return out


def open_interest_changes(oi: pd.DataFrame, *, window: int = 30) -> pd.DataFrame:
    """Separate one-interval fractional changes and level percentiles for quantity and value.

    A zero baseline has no defined fractional change. Compare base units with
    base units, and quote notional with quote notional, within each contract.
    """
    out = _observations(oi, "observed_at", window)
    _check_grid(out, "observed_at")
    if (
        not out["currency"].isin(["USDT"]).all()
        or not out["unit"].eq(out["source_id"].str[:3]).fillna(False).all()
    ):
        raise ValueError("Open interest requires base-asset units and USDT notional")
    for field in ("quantity", "notional"):
        values = _numeric(out[field])
        if values.isna().any() or not np.isfinite(values).all() or values.lt(0).any():
            raise ValueError(f"Expected nonnegative, finite {field}")
        out[field] = values
        prior = out.groupby("instrument_id")[field].shift()
        out[f"{field}_change"] = values / prior.where(prior != 0) - 1
        out[f"{field}_percentile"] = _percentile(out, field, window)
    return out


def _turnover(basis: pd.DataFrame, bars: pd.DataFrame) -> pd.DataFrame:
    if not bars["volume_unit"].eq(bars["source_id"].str[:3]).fillna(False).all():
        raise ValueError("Expected base-asset trade volume for both markets")
    trades = bars[["instrument_id", "bar_end", "volume", "quote_volume"]].copy()
    trades["bar_end"] = pd.to_datetime(trades["bar_end"], utc=True)
    for field in ("volume", "quote_volume"):
        values = _numeric(trades[field])
        if values.isna().any() or not np.isfinite(values).all() or values.lt(0).any():
            raise ValueError(f"Expected finite nonnegative {field}")
        trades[field] = values.astype(float)
    spot = trades["instrument_id"].str.startswith("BINANCE:SPOT:")
    cash = trades.loc[spot, ["instrument_id", "bar_end", "quote_volume"]].rename(
        columns={"instrument_id": "spot_id", "quote_volume": "spot_quote_volume"}
    )
    futures = trades.loc[~spot].rename(
        columns={"volume": "perp_volume", "quote_volume": "perp_quote_volume"}
    )
    out = basis.merge(cash, on=["spot_id", "bar_end"], validate="one_to_one")
    out = out.merge(futures, on=["instrument_id", "bar_end"], validate="one_to_one")
    total = out["spot_quote_volume"] + out["perp_quote_volume"]
    out["perp_quote_share"] = out["perp_quote_volume"] / total.where(total > 0)
    return out


def _at_close(
    bars: pd.DataFrame, history: pd.DataFrame, field: str, limit: pd.Timedelta
) -> pd.DataFrame:
    # Normalise precision before comparing, without rounding a later event back to the close.
    history[field] = history[field].astype("datetime64[ns, UTC]")
    joined = pd.merge_asof(
        bars,
        history.sort_values(field),
        left_on="bar_end",
        right_on=field,
        by="instrument_id",
        direction="backward",
    )
    age = joined["bar_end"] - joined[field]
    funding = field == "settled_at"
    prefix = "funding" if funding else "oi"
    stale = age.gt(limit) if funding else age.ge(limit)
    joined[f"{prefix}_age_hours"] = age / pd.Timedelta(hours=1)
    joined[f"{prefix}_reason"] = np.select([age.isna(), stale], ["missing", "stale"], "")
    values = history.columns.difference(["instrument_id", field])
    joined.loc[stale, values] = np.nan
    return joined


def perp_crowding(
    bars: pd.DataFrame,
    funding: pd.DataFrame,
    oi: pd.DataFrame,
    *,
    window: int = 30,
    funding_window: int = 30,
    max_funding_age: str | pd.Timedelta = "9h",
) -> pd.DataFrame:
    """Describe perpetual participation, basis, settled funding and open interest at each close.

    Pass complete Binance spot and perpetual trade bars, funding settlements and
    open interest frames. Each input must contain observations. Both markets need
    identical completed candles. Internal gaps in the fixed bar or OI grids fail.
    Each UTC bar_end includes only that contract's latest settlement and OI sample
    at or before the close. These are exchange timestamps, with no guarantee of
    historical publication time. A sample exactly at the query end needs a later
    exclusive end in the source query.

    interval is the bar cadence. oi_interval is the independent OI cadence.
    OI expires at the next scheduled observation. A settlement expires after
    max_funding_age, a freshness threshold, not an assumed settlement schedule.
    A missing or stale match leaves values null and records funding_reason or
    oi_reason. Timestamps and ages in hours survive expiry. elapsed_hours is
    measured between actual settlements. Percentiles use the previous window
    bars for basis, window OI observations for levels and funding_window actual
    settlements for rates. Ties count half. Repeated matches never add history.

    perp_quote_share divides this bar's perpetual USDT turnover by combined
    perpetual and spot USDT turnover. oi_to_perp_volume divides the latest
    eligible OI quantity by this bar's perpetual volume in the same base asset.
    Compare like bar lengths. Neither ratio identifies account leverage, trader
    direction or liquidation risk. Zero denominators yield null. Status is
    incomplete for missing or stale inputs, otherwise warmup, undefined or
    complete. The warmup and undefined tuples identify affected fields.
    """
    if not isinstance(max_funding_age, (str, pd.Timedelta)):
        raise TypeError("max_funding_age requires an explicit duration such as '9h'")
    limit = pd.Timedelta(max_funding_age)
    if pd.isna(limit) or limit <= pd.Timedelta(0):
        raise ValueError("max_funding_age must be a positive duration")
    basis = perp_basis(bars, window=window)
    rates = funding_history(funding, window=funding_window)
    interest = open_interest_changes(oi, window=window)
    interest["_oi_number"] = interest.groupby("instrument_id").cumcount() + 1
    out = _turnover(basis, bars).sort_values("bar_end")
    out["bar_end"] = out["bar_end"].astype("datetime64[ns, UTC]")
    out["unit"] = out["source_id"].str[:3]
    out["oi_interval"] = interest["interval"].iloc[0]
    step = pd.Timedelta(out["oi_interval"].iloc[0].replace("d", "D"))
    rate_fields = [
        "instrument_id",
        "settled_at",
        "rate_decimal",
        "rate_bps",
        "rate_percentile",
        "elapsed_hours",
    ]
    oi_fields = [
        "instrument_id",
        "observed_at",
        "_oi_number",
        "quantity",
        "quantity_change",
        "quantity_percentile",
        "notional",
        "notional_change",
        "notional_percentile",
    ]
    out = _at_close(out, rates[rate_fields].copy(), "settled_at", limit)
    out = _at_close(out, interest[oi_fields].copy(), "observed_at", step)
    out["oi_to_perp_volume"] = out["quantity"] / out["perp_volume"].where(out["perp_volume"] > 0)
    _crowding_status(out)
    return out.sort_values(["instrument_id", "bar_end"], ignore_index=True)


def _crowding_status(out: pd.DataFrame) -> None:
    fresh_funding = out["funding_reason"].eq("")
    fresh_oi = out["oi_reason"].eq("")
    first_oi = out.pop("_oi_number").eq(1)
    warmup = out[["basis_percentile"]].isna()
    warmup["rate_percentile"] = fresh_funding & out["rate_percentile"].isna()
    warmup["elapsed_hours"] = fresh_funding & out["elapsed_hours"].isna()
    undefined = out[["perp_quote_share", "oi_to_perp_volume"]].isna()
    undefined["oi_to_perp_volume"] &= fresh_oi
    for field in ("quantity", "notional"):
        warmup[f"{field}_percentile"] = fresh_oi & out[f"{field}_percentile"].isna()
        warmup[f"{field}_change"] = first_oi
        undefined[f"{field}_change"] = fresh_oi & ~first_oi & out[f"{field}_change"].isna()
    for name, mask in (("warmup", warmup), ("undefined", undefined)):
        names = mask.columns.to_numpy()
        out[name] = [tuple(names[row]) for row in mask.to_numpy()]
    out["status"] = np.select(
        [~(fresh_funding & fresh_oi), warmup.any(axis=1), undefined.any(axis=1)],
        ["incomplete", "warmup", "undefined"],
        "complete",
    )
