"""Daily market changes against strictly historical baselines."""

import operator
from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Real

import numpy as np
import pandas as pd

from .market import _ordered_bars, _price_change, breadth

_METRICS = ("ret_1", "return_z", "relative_volume", "realized_vol", "vs_high")
_COMPARE = {">=": operator.ge, "<=": operator.le, ">": operator.gt, "<": operator.lt}
_MIN_OBSERVATIONS = 2


@dataclass(frozen=True)
class MonitorResult:
    """Per-instrument metrics, fixed-universe internals and explicit threshold hits."""

    metrics: pd.DataFrame
    internals: pd.DataFrame
    hits: pd.DataFrame


def _threshold_hits(
    metrics: pd.DataFrame, thresholds: Mapping[str, tuple[str, float]]
) -> pd.DataFrame:
    keys = ["bar_end", "instrument_id"]
    hits = []
    for metric, rule in thresholds.items():
        if metric not in _METRICS:
            raise ValueError(f"Unknown metric {metric!r}. Choose from {_METRICS}")
        match rule:
            case (str() as op, level):
                pass
            case _:
                raise ValueError(f"{metric} requires an (operator, threshold) pair")
        if op not in _COMPARE:
            raise ValueError(f"Unsupported operator {op!r}")
        if isinstance(level, bool) or not isinstance(level, Real) or not np.isfinite(level):
            raise ValueError(f"Expected a finite threshold for {metric}")
        mask = _COMPARE[op](metrics[metric], level)
        match = metrics.loc[mask, keys].assign(
            metric=metric, value=metrics.loc[mask, metric], operator=op, threshold=level
        )
        hits.append(match)
    if not hits:
        return pd.DataFrame(columns=[*keys, "metric", "value", "operator", "threshold"])
    return pd.concat(hits, ignore_index=True).sort_values([*keys, "metric"], ignore_index=True)


def market_monitor(
    bars: pd.DataFrame,
    *,
    window: int = 20,
    annualization: int = 252,
    thresholds: Mapping[str, tuple[str, float]] | None = None,
) -> MonitorResult:
    """Monitor all eligible sessions in data.bars(...).require_complete().frame.

    Use one aligned daily universe with measured volumes. The first output
    requires window + 2 closes. All baselines use the prior window only.
    ret_1 and vs_high are fractional changes. realized_vol annualizes the
    sample standard deviation of the prior close returns (use 365 for crypto).
    return_z is undefined for constant prior returns. relative_volume is
    undefined when prior mean volume is zero. Undefined ratios never trigger.

    Example thresholds: {"relative_volume": (">=", 2), "ret_1": ("<", -0.05)}.
    Each matching rule emits a separate row. No default signals are assumed.
    """
    if not bars["interval"].eq("1d").all() or bars["interval"].isna().any():
        raise ValueError("Expected daily bars")
    data = _ordered_bars(bars, window).reset_index(drop=True)
    window = int(window)
    if window < _MIN_OBSERVATIONS:
        raise ValueError("Sample volatility requires at least two prior returns")
    if (
        isinstance(annualization, bool)
        or not isinstance(annualization, (int, np.integer))
        or annualization < 1
    ):
        raise ValueError("annualization must be a positive integer")
    for key in ("source", "currency"):
        if data[key].isna().any() or data[key].nunique() != 1:
            raise ValueError(f"Expected one {key} for comparison")
    if data.groupby("bar_end")["bar_start"].nunique().gt(1).any():
        raise ValueError("Expected identical session opens")
    if "session_date" in data and (
        data["session_date"].isna().any()
        or data.groupby("bar_end")["session_date"].nunique().gt(1).any()
        or data.duplicated(["instrument_id", "session_date"]).any()
    ):
        raise ValueError("Expected aligned daily session dates")
    if "volume_unit" in data and (
        data["volume_unit"].isna().any()
        or data.groupby("instrument_id")["volume_unit"].nunique().gt(1).any()
    ):
        raise ValueError("Expected one volume unit per instrument")
    for key in ("volume", "high"):
        data[key] = pd.to_numeric(data[key], errors="raise")
        if data[key].isna().any() or not np.isfinite(data[key]).all():
            raise ValueError(f"Missing or non-finite {key}")
    if (data["volume"] < 0).any() or (data["high"] < data["close"]).any():
        raise ValueError("Invalid volume or high")

    # breadth also checks that every instrument has exactly the same close times.
    internals = breadth(data, periods=1).iloc[window:].reset_index(drop=True)
    if internals.empty:
        raise ValueError(f"Each instrument needs at least {window + 2} daily bars")
    groups = data.groupby("instrument_id", observed=True)
    data["ret_1"] = _price_change(data["close"], groups["close"].shift())
    prior = groups[["ret_1", "volume", "close", "high"]].shift(1)
    rolling = prior.groupby(data["instrument_id"], observed=True).rolling(window)
    means = rolling.mean().droplevel(0)
    highs = rolling["high"].max().droplevel(0)
    sigma = rolling["ret_1"].std().droplevel(0)
    # Identical gross returns can differ by one floating-point step after division.
    bounds = rolling["ret_1"].agg(["min", "max"]).droplevel(0).dropna()
    rounding = np.spacing((1 + bounds["max"]).clip(lower=1))
    sigma.loc[bounds.index[bounds["max"] - bounds["min"] <= rounding]] = 0.0
    data["realized_vol"] = sigma * np.sqrt(annualization)
    data["return_z"] = (data["ret_1"] - means["ret_1"]) / sigma.where(sigma > 0)
    data["relative_volume"] = data["volume"] / means["volume"].where(means["volume"] > 0)
    data["vs_high"] = _price_change(data["close"], highs)
    data["above_ma"] = data["close"] > means["close"]
    columns = ["bar_end", "instrument_id", "close", "volume", *_METRICS, "above_ma"]
    metrics = data.loc[groups.cumcount() > window, columns].sort_values(
        ["bar_end", "instrument_id"], ignore_index=True
    )
    above_ma = metrics.groupby("bar_end")["above_ma"].mean()
    internals["above_ma_fraction"] = internals["bar_end"].map(above_ma)
    hits = _threshold_hits(metrics, {} if thresholds is None else thresholds)
    return MonitorResult(metrics, internals, hits)
