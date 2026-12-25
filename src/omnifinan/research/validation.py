"""Chronological validation of a single, preselected cross-sectional factor."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..analysis.factor_backtest import (
    _LABEL,
    build_cross_sectional_weights,
    perf_stats,
    run_daily_backtest,
)
from ..analysis.factor_mining import add_candidate_factors, daily_ic
from .market import _ordered_bars

_MIN_CLOSE_LAG = 2
_KEYS = {"date_col": "session_date", "symbol_col": "instrument_id"}


@dataclass(frozen=True)
class ValidationResult:
    """Segment statistics, continuous P&L, eligible labels and executed target snapshots."""

    summary: pd.DataFrame
    daily: pd.DataFrame
    labels: pd.DataFrame
    targets: pd.DataFrame


def _daily_panel(bars: pd.DataFrame, horizon: int) -> pd.DataFrame:
    panel = _ordered_bars(bars, horizon).reset_index(drop=True)
    if "interval" in panel and (panel["interval"].isna().any() or panel["interval"].ne("1d").any()):
        raise ValueError("Daily validation requires interval='1d'")
    if "currency" in panel and (panel["currency"].isna().any() or panel["currency"].nunique() != 1):
        raise ValueError("Daily validation requires one currency")
    dates = pd.to_datetime(panel["session_date"])
    if dates.dt.tz is not None or not dates.equals(dates.dt.normalize()):
        raise ValueError("session_date must contain local calendar dates")
    panel["session_date"] = dates
    by_day = panel.groupby("session_date")
    if (
        dates.isna().any()
        or panel.duplicated(["session_date", "instrument_id"]).any()
        or (by_day.size() != panel["instrument_id"].nunique()).any()
        or (by_day["bar_start"].nunique() != 1).any()
        or (by_day["bar_end"].nunique() != 1).any()
        or not by_day["bar_end"].first().is_monotonic_increasing
        or panel["price_basis"].nunique() != 1
    ):
        raise ValueError("Supply complete aligned daily bars in a single price basis")
    return add_candidate_factors(
        panel, group_col="instrument_id", date_col="session_date", forward_horizon=horizon
    )


def _summarize(daily: pd.DataFrame, labels: pd.DataFrame, annualization: int) -> pd.DataFrame:
    rows = []
    for sample in ("in_sample", "out_of_sample"):
        window = daily.loc[daily["sample"] == sample]
        pairs = labels.loc[labels["sample"] == sample]
        if window.empty or pairs.empty:
            raise ValueError(f"Insufficient history for complete {sample} labels and returns")
        equity = (1 + window["net_ret"]).cumprod()
        stats = perf_stats(window["net_ret"], equity, annualization=annualization)
        benchmark = (1 + window["bench_ret"]).prod() - 1
        # Correlations of constant cross-sections are undefined.
        varied = pairs.groupby("session_date")[["score", "forward_return"]].transform("nunique")
        rank_ic = daily_ic(
            pairs.loc[(varied > 1).all(axis=1)],
            "score",
            label_col="forward_return",
            date_col="session_date",
            method="spearman",
            min_obs=2,
        )
        rows.append(
            {
                "sample": sample,
                "sessions": len(window),
                **stats,
                "benchmark_return": benchmark,
                "excess_return": stats["total_return"] - benchmark,
                "turnover": window["turnover"].sum(),
                "cost_sum": window["cost"].sum(),
                "rank_ic": rank_ic.mean(),
                "ic_days": rank_ic.count(),
            }
        )
    return pd.DataFrame(rows).set_index("sample")


def _check_lag(execution_lag) -> int:
    if (
        isinstance(execution_lag, bool)
        or not isinstance(execution_lag, (int, np.integer))
        or execution_lag < _MIN_CLOSE_LAG
    ):
        raise ValueError("execution_lag must be at least 2 for close-based signals")
    return int(execution_lag)


def _factor_targets(panel, rule, execution_lag):
    score_col = rule["score_col"]
    if _LABEL.search(score_col):
        raise ValueError("A forward label cannot be a signal")
    if not pd.api.types.is_numeric_dtype(panel[score_col]):
        raise ValueError("score_col must be numeric")
    # An external score may already be known at the first close. Only the
    # return series needs a preceding price. All input closes were validated.
    targets = build_cross_sectional_weights(panel, ret_col=None, **rule, **_KEYS)
    sessions = panel["session_date"].drop_duplicates().reset_index(drop=True)
    trades = sessions.shift(1 - execution_lag)
    targets["execution_date"] = targets["session_date"].map(pd.Series(trades.array, index=sessions))
    targets = targets.loc[targets["execution_date"] < sessions.max()].copy()
    if targets.empty:
        raise ValueError("No executable targets in the supplied history")
    return targets


def _execution_returns(returns, targets, cost_rate, *, liquidate):
    """Book entry and turnover costs at fill closes. Windows start flat."""
    fills = targets.assign(session_date=targets["execution_date"])
    daily = run_daily_backtest(returns, fills, execution_lag=1, cost_rate=cost_rate, **_KEYS)
    # The underlying backtest books turnover on the first return row. The
    # corresponding fill is at the preceding close, possibly before the split.
    daily[["turnover", "cost"]] = daily[["turnover", "cost"]].shift(-1, fill_value=0.0)
    if liquidate:
        final = fills.loc[fills.session_date == fills.session_date.max(), "target_w"]
        exit_turnover = final.abs().sum()
        daily.loc[daily.index[-1], "turnover"] = exit_turnover
        daily.loc[daily.index[-1], "cost"] = exit_turnover * cost_rate
    daily["net_ret"] = daily["gross_ret"] - daily["cost"]
    if (daily["net_ret"] <= -1).any():
        raise ValueError("Strategy exhausted capital; subsequent returns are undefined")
    daily["equity"] = (1 + daily["net_ret"]).cumprod()
    daily["drawdown"] = daily["equity"] / daily["equity"].cummax().clip(lower=1) - 1
    daily.loc[daily.index[0], "bench_ret"] = 0.0
    daily["bench_equity"] = (1 + daily["bench_ret"]).cumprod()
    daily["bar_end"] = returns.groupby("session_date").bar_end.first()
    return daily


def validate_factor(
    bars: pd.DataFrame,
    *,
    score_col: str,
    split_date: str | pd.Timestamp,
    forward_horizon: int = 5,
    quantile: float = 0.2,
    min_universe: int = 2,
    long_short: bool = False,
    execution_lag: int = _MIN_CLOSE_LAG,
    cost_rate: float = 0.001,
    annualization: int = 252,
) -> ValidationResult:
    """Compare one fixed rule before and from split_date, without fitting or tuning.

    Supply aligned, complete daily bars from data.bars(...).require_complete().
    Built-in scores (e.g. ret_5) are recalculated. External numeric scores must
    be available at the signal close. Common label names are rejected, but
    names cannot verify the timing of custom or renamed scores. The caller
    controls the historical universe.

    A signal on t trades at the close of t + lag - 1 and first earns a return
    on t + lag. Costs apply at that trade close. Fixed targets persist across
    the split. No terminal rebalance or forced liquidation is assumed. The
    benchmark is the daily equal-weight universe from initial entry, cost-free.
    Labels measure forward_horizon closes from entry and only affect diagnostics.
    """
    execution_lag = _check_lag(execution_lag)
    split = pd.Timestamp(split_date)
    if pd.isna(split) or split.tzinfo is not None or split != split.normalize():
        raise ValueError("split_date must be a session date without a time or timezone")
    panel = _daily_panel(bars, forward_horizon)
    if panel.price_basis.isin(["mark", "index"]).any():
        raise ValueError("Reference prices cannot serve as execution prices")
    rule = dict(
        score_col=score_col, quantile=quantile, min_universe=min_universe, long_short=long_short
    )
    targets = _factor_targets(panel, rule, execution_lag)

    # Calculate labels in a separate table. Lag the *entry*, purge labels that
    # straddle the split and omit incomplete horizons at the end of the sample.
    by_asset = panel.groupby("instrument_id", observed=True)
    label = f"fwd_ret_{forward_horizon}"
    labels = (
        panel[["session_date", "instrument_id"]]
        .assign(
            score=panel[score_col],
            entry_date=by_asset["session_date"].shift(1 - execution_lag),
            label_end=by_asset[f"{label}_end"].shift(1 - execution_lag),
            forward_return=by_asset[label].shift(1 - execution_lag),
        )
        .dropna()
    )
    labels = labels.loc[
        labels["session_date"].isin(targets["session_date"])
        & ((labels["session_date"] >= split) | (labels["label_end"] < split))
    ].copy()
    labels["sample"] = np.where(labels["session_date"] < split, "in_sample", "out_of_sample")

    returns = panel.loc[panel.session_date >= targets.execution_date.min()]
    daily = _execution_returns(returns, targets, cost_rate, liquidate=False)
    daily["sample"] = np.where(daily.index < split, "in_sample", "out_of_sample")
    summary = _summarize(daily, labels, annualization)
    return ValidationResult(summary, daily, labels.reset_index(drop=True), targets)
