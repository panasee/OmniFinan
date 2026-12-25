"""Condition daily strategy results on a reference market's prior closes."""

from dataclasses import dataclass
from numbers import Real

import numpy as np
import pandas as pd

from .market import _ordered_bars
from .validation import ValidationResult
from .walk_forward import WalkForwardResult

_MIN_WINDOW = 2


@dataclass(frozen=True)
class RegimeResult:
    """Grouped performance and dated observations including unclassified sessions."""

    summary: pd.DataFrame
    daily: pd.DataFrame


def _states(reference, window, annualization, threshold):
    bars = _ordered_bars(reference, window)
    window = int(window)
    if window < _MIN_WINDOW:
        raise ValueError("Sample volatility requires at least two returns")
    if bars.instrument_id.nunique() != 1 or not bars.interval.eq("1d").all():
        raise ValueError("Supply a single daily reference instrument")
    days = pd.to_datetime(bars.session_date)
    if (
        days.dt.tz is not None
        or not days.equals(days.dt.normalize())
        or days.duplicated().any()
        or not days.is_monotonic_increasing
    ):
        raise ValueError("Expected unique chronological session dates")
    bars = bars.set_index(days)
    prior = bars.close.shift()
    change = prior.pct_change(window, fill_method=None)
    vol = prior.pct_change(fill_method=None).rolling(window).std() * np.sqrt(annualization)
    states = pd.DataFrame(
        {
            "reference": bars.instrument_id,
            "reference_close_at": bars.bar_end,
            "state_at": bars.bar_end.shift(),
            "prior_return": change,
            "prior_volatility": vol,
        }
    )
    if not np.isfinite(states[["prior_return", "prior_volatility"]].dropna()).all().all():
        raise ValueError("Non-finite reference return or volatility")
    ready = vol.notna()
    trend = np.select([change.gt(0), change.lt(0)], ["up", "down"], default="flat")
    states["trend"] = np.where(ready, trend, "warmup")
    states["volatility"] = np.where(ready, np.where(vol >= threshold, "high", "low"), "warmup")
    return states


def regime_performance(
    study: ValidationResult | WalkForwardResult,
    reference: pd.DataFrame,
    *,
    vol_threshold: float,
    window: int = 20,
    annualization: int = 252,
) -> RegimeResult:
    """Group net returns by the previous close's trend and annualized volatility.

    Supply validate_factor or walk_forward results and one complete daily
    reference instrument sharing the strategy's session dates and closing clock.
    Closing timestamps must match exactly. The reference labels conditions.
    The strategy benchmark remains the original cost-free equal-weight universe.

    On outcome day t, use the reference return from t-window-1 to t-1 and
    the sample standard deviation of those window daily returns times the
    square root of annualization. High includes equality to the preselected
    fractional vol_threshold. Include window + 1 earlier reference closes to
    classify the first day. Insufficient history stays in the warmup group.

    Keep in-sample and out-of-sample results separate. Walk-forward results use
    only selected test days. Each group reports arithmetic daily means, including
    booked entry and exit costs. The groups can be discontinuous. net_vs_sample
    compares with the mean of all classified days in the same sample. Grouping
    does not simulate entering or exiting when the regime changes.
    """
    if (
        isinstance(vol_threshold, bool)
        or not isinstance(vol_threshold, Real)
        or not np.isfinite(vol_threshold)
        or vol_threshold <= 0
    ):
        raise ValueError("vol_threshold must be a positive finite fraction")
    if (
        isinstance(annualization, bool)
        or not isinstance(annualization, (int, np.integer))
        or annualization < 1
    ):
        raise ValueError("annualization must be a positive integer")
    if not isinstance(study, (ValidationResult, WalkForwardResult)):
        raise TypeError("Supply validate_factor or walk_forward results")
    states = _states(reference, window, annualization, vol_threshold)
    path = study.daily
    if path.empty or not path.index.is_unique or not path.index.is_monotonic_increasing:
        raise ValueError("Expected unique chronological strategy sessions")
    if not states.loc[path.index[0] : path.index[-1]].index.equals(path.index):
        raise ValueError("The reference must cover exactly the strategy sessions within its window")
    daily = path.join(states, validate="one_to_one")
    if "bar_end" not in path or not daily.bar_end.eq(daily.pop("reference_close_at")).all():
        raise ValueError("Expected the same closing times for the reference and strategy")
    if isinstance(study, WalkForwardResult):
        daily["sample"] = "out_of_sample"
    daily["excess"] = daily.net_ret - daily.bench_ret
    daily["positive"] = daily.net_ret > 0
    classified = daily.trend != "warmup"
    daily["net_vs_sample"] = daily.net_ret.where(classified)
    daily["net_vs_sample"] -= daily.groupby("sample")["net_vs_sample"].transform("mean")
    summary = daily.groupby(["sample", "reference", "trend", "volatility"], as_index=False).agg(
        sessions=("net_ret", "size"),
        mean_daily_net=("net_ret", "mean"),
        mean_daily_benchmark=("bench_ret", "mean"),
        mean_daily_excess=("excess", "mean"),
        net_vs_sample=("net_vs_sample", "mean"),
        win_rate=("positive", "mean"),
        turnover=("turnover", "sum"),
        cost_sum=("cost", "sum"),
    )
    return RegimeResult(summary, daily)
