"""Batch indicators on complete bars, without cross-instrument history."""

import numpy as np
import pandas as pd

from ..analysis import technical
from .market import _ordered_bars

_MIN_WINDOW = 2


def _window(count: int, name: str) -> int:
    if isinstance(count, bool) or not isinstance(count, (int, np.integer)) or count < _MIN_WINDOW:
        raise ValueError(f"{name} must be an integer of at least two")
    return int(count)


def _prices(
    ordered: pd.DataFrame, *, include_volume: bool, allow_missing_volume: bool = False
) -> pd.DataFrame:
    # Float differences avoid unsigned integer wrap-around on a down bar.
    prices = ordered[["close", "high", "low"]].astype(float)
    if not np.isfinite(prices).all().all():
        raise ValueError("Prices must be finite")
    if (prices["low"] <= 0).any() or not prices["close"].between(
        prices["low"], prices["high"]
    ).all():
        raise ValueError("Expected 0 < low <= close <= high")
    if not include_volume:
        return prices
    if allow_missing_volume and "volume" not in ordered:
        return prices.assign(volume=np.nan)
    volume = pd.to_numeric(ordered["volume"], errors="raise").astype(float)
    measured = ordered["volume"].notna()
    if (
        (not allow_missing_volume and not measured.all())
        or not np.isfinite(volume[measured]).all()
        or (volume < 0).any()
    ):
        raise ValueError("Expected finite nonnegative volume")
    if "volume_unit" in ordered:
        units = ordered.loc[measured, "volume_unit"]
        if (
            units.isna().any()
            or units.groupby(ordered["instrument_id"], observed=True).nunique().gt(1).any()
        ):
            raise ValueError("Expected one volume_unit per instrument")
    return prices.assign(volume=volume)


def _field_names(mask: pd.DataFrame) -> list[tuple[str, ...]]:
    fields = mask.columns.to_numpy()
    return [tuple(fields[row]) for row in mask.to_numpy()]


def _indicators(frame: pd.DataFrame, window: int, period: int, include_obv: bool) -> pd.DataFrame:
    """Run the single-instrument formulas on the full prefix before masking warm-up."""
    upper, lower = technical.calculate_bollinger_bands(frame, window)
    directional = technical.calculate_adx(frame, period)
    macd, signal = technical.calculate_macd(frame)
    signal_start = technical.MACD_SLOW + technical.MACD_SIGNAL - 1
    columns = {
        "sma": (window, frame["close"].rolling(window).mean()),
        "ema": (window, technical.calculate_ema(frame, window)),
        "bb_upper": (window, upper),
        "bb_lower": (window, lower),
        "rsi": (period + 1, technical.calculate_rsi(frame, period)),
        "atr": (period, technical.calculate_atr(frame, period)),
        "plus_di": (period + 1, directional["+di"]),
        "minus_di": (period + 1, directional["-di"]),
        "adx": (2 * period, directional["adx"]),
        "macd": (technical.MACD_SLOW, macd),
        "macd_signal": (signal_start, signal),
        "macd_hist": (signal_start, macd - signal),
    }
    if include_obv:
        columns["obv"] = (1, technical.calculate_obv(frame))
    values = pd.DataFrame({name: series for name, (_, series) in columns.items()})
    seen = np.arange(1, len(frame) + 1)
    warmup = pd.DataFrame(
        {name: seen < count for name, (count, _) in columns.items()}, index=frame.index
    )
    result = values.mask(warmup)
    result["warmup"] = _field_names(warmup)
    result["undefined"] = _field_names(values.isna() & ~warmup)
    return result


def technical_indicators(
    bars: pd.DataFrame, *, window: int = 20, period: int = 14, include_obv: bool = True
) -> pd.DataFrame:
    """Append indicators ordered by instrument and start time, retaining source row labels.

    Use data.bars(...).require_complete().frame. Counts refer to completed bars,
    including the current close. SMA, EMA and Bollinger bands (two sample standard
    deviations) use window bars. ATR uses period bars, RSI and DI need period + 1,
    ADX needs 2 * period. MACD is published from bar 26, its signal and difference
    from bar 34. Recursive calculations include their warm-up histories. OBV starts
    at zero. Set include_obv=False for prices without measured volume.

    Each NaN indicator is named in either warmup (insufficient observations)
    or undefined (e.g. a flat RSI). Neither condition replaces an observed zero.
    """
    window, period = _window(window, "window"), _window(period, "period")
    if not isinstance(include_obv, bool):
        raise TypeError("include_obv must be a boolean")

    # Positional keys prevent cross-joining duplicate row labels.
    ordered = _ordered_bars(bars.reset_index(drop=True), window)
    prices = _prices(ordered, include_volume=include_obv)
    by_name = ordered.groupby("instrument_id", observed=True, sort=False)
    values = pd.concat(
        _indicators(prices.loc[group.index], window, period, include_obv) for _, group in by_name
    )
    collisions = ordered.columns.intersection(values.columns)
    if len(collisions):
        raise ValueError(f"Already present indicator columns: {list(collisions)}")
    result = pd.concat([ordered, values], axis=1)
    result.index = bars.index.take(result.index)
    return result


def _structure(frame: pd.DataFrame, window: int) -> pd.DataFrame:
    prior = frame[["low", "high", "close", "volume"]].shift(1)
    history = prior.rolling(window)
    support = history["low"].min()
    resistance = history["high"].max()
    mean_volume = history["volume"].mean()
    warmup = support.isna()
    close, volume = frame["close"], frame["volume"]
    fields = (
        "instrument_id",
        "bar_end",
        "interval",
        "price_basis",
        "currency",
        "close",
        "volume",
        "volume_unit",
    )
    return frame[[key for key in fields if key in frame]].assign(
        window=window,
        status=np.where(warmup, "warmup", "ready"),
        support=support,
        resistance=resistance,
        vs_support=close / support - 1,
        vs_resistance=close / resistance - 1,
        breakout=(close > resistance).astype("boolean").mask(warmup),
        breakdown=(close < support).astype("boolean").mask(warmup),
        prior_trend=prior["close"] / close.shift(window) - 1,
        relative_volume=volume / mean_volume.where(mean_volume > 0),
        volume_reason=np.select(
            [warmup, volume.isna(), mean_volume.isna(), mean_volume.eq(0)],
            ["warmup", "missing_current", "missing_history", "zero_baseline"],
            default=None,
        ),
    )


def price_structure(
    bars: pd.DataFrame, *, windows: tuple[int, ...] | list[int] = (5, 20, 60)
) -> pd.DataFrame:
    """Compare each completed close and volume with strictly prior trading ranges.

    Pass data.bars(...).require_complete().frame and distinct windows of at
    least two bars. The output has one row per instrument, bar_end and window,
    sorted by those keys. Windows count observed native bars without resampling
    or inferring gaps. Each instrument is independent and may use its own interval.

    At bar t, support and resistance are the minimum low and maximum high of
    bars t-n through t-1. vs_support and vs_resistance are close / level - 1.
    breakout and breakdown require a close strictly above or below that range.
    prior_trend is close[t-1] / close[t-n] - 1, spanning n-1 changes. The first
    n rows per instrument and window have status="warmup" and null metrics.

    Once status="ready", relative_volume divides current volume by the mean
    of those n prior volumes. A measured zero is valid with a positive baseline.
    Otherwise a missing ratio has volume_reason="missing_current" (including
    absent volume), "missing_history" or "zero_baseline", in that priority.
    Price metrics remain available when volume is unavailable.
    """
    if not isinstance(windows, (tuple, list)) or not windows:
        raise ValueError("windows must be a nonempty tuple or list")
    counts = [_window(n, "Each entry in windows") for n in windows]
    if len(set(counts)) != len(counts):
        raise ValueError("windows must contain distinct values")
    ordered = _ordered_bars(bars.reset_index(drop=True), counts[0])
    prices = _prices(ordered, include_volume=True, allow_missing_volume=True)
    ordered[prices.columns] = prices
    groups = ordered.groupby("instrument_id", observed=True, sort=False)
    result = pd.concat(_structure(frame, n) for _, frame in groups for n in counts)
    return result.sort_values(["instrument_id", "bar_end", "window"], ignore_index=True)
