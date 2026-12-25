"""Cross-sectional factor backtest helpers."""

from __future__ import annotations

import re
from numbers import Real

import numpy as np
import pandas as pd

from .factor_mining import _filter_by_date_range

_LABEL = re.compile(
    r"(^|_)(fwd|forward|future|label|lead|next|target|entry_price|exit_price)($|_)", re.I
)


def build_cross_sectional_weights(
    frame: pd.DataFrame,
    *,
    score_col: str,
    date_col: str = "date",
    symbol_col: str = "symbol",
    ret_col: str | None = "ret_1",
    start_date: str | pd.Timestamp | None = None,
    end_date: str | pd.Timestamp | None = None,
    quantile: float = 0.2,
    min_universe: int = 8,
    long_short: bool = True,
) -> pd.DataFrame:
    """Allocate equal weights within each tail; long-short gross exposure is 2.

    Each target date is a full snapshot. Days below the minimum have no
    rebalance. Ties are resolved deterministically by symbol. Set ret_col=None
    when eligibility is determined by scores on separately verified price bars.
    """
    if _LABEL.search(score_col) or (ret_col is not None and _LABEL.search(ret_col)):
        raise ValueError("A forward label cannot determine weights or eligibility")
    if not isinstance(long_short, bool):
        raise ValueError("long_short must be a boolean")
    if (
        isinstance(quantile, bool)
        or not isinstance(quantile, Real)
        or not 0 < quantile <= (0.5 if long_short else 1.0)
    ):
        raise ValueError("quantile must be positive and cannot overlap the two tails")
    if (
        isinstance(min_universe, bool)
        or not isinstance(min_universe, (int, np.integer))
        or min_universe < (2 if long_short else 1)
    ):
        raise ValueError("min_universe must allow at least one instrument per side")
    frame = _filter_by_date_range(
        frame,
        date_col=date_col,
        start_date=start_date,
        end_date=end_date,
    )
    keys = [date_col, symbol_col]
    if frame[keys].isna().any().any() or frame.duplicated(keys).any():
        raise ValueError("Each weight input must have a unique, non-null date and symbol")
    if frame[score_col].dtype.kind not in "iuf":
        # Rank numeric strings by value just as in the finite-value check below.
        scores = pd.to_numeric(frame[score_col], errors="raise")
        if scores.dtype.kind not in "iuf" or not scores.isna().equals(frame[score_col].isna()):
            raise ValueError("Expected real numeric scores")
        frame = frame.assign(**{score_col: scores})
    records: list[dict[str, object]] = []
    required = [score_col] if ret_col is None else [score_col, ret_col]
    for dt, g in frame.groupby(date_col):
        tradable = g.dropna(subset=required)
        if not np.isfinite(tradable[required].to_numpy(dtype=float)).all():
            raise ValueError("Scores and returns must be finite")
        n = len(tradable)
        if n < min_universe:
            continue

        k = max(1, int(n * quantile))
        ranked = tradable.sort_values([score_col, symbol_col])
        long_names = ranked.tail(k)[symbol_col].tolist()

        records.extend({date_col: dt, symbol_col: sym, "target_w": 1.0 / k} for sym in long_names)
        if long_short:
            short_names = ranked.head(k)[symbol_col].tolist()
            records.extend(
                {date_col: dt, symbol_col: sym, "target_w": -1.0 / k} for sym in short_names
            )
    return pd.DataFrame(records, columns=[date_col, symbol_col, "target_w"])


def run_daily_backtest(
    frame: pd.DataFrame,
    weights: pd.DataFrame,
    *,
    date_col: str = "date",
    symbol_col: str = "symbol",
    ret_col: str = "ret_1",
    start_date: str | pd.Timestamp | None = None,
    end_date: str | pd.Timestamp | None = None,
    cost_rate: float = 0.001,
    execution_lag: int = 1,
) -> pd.DataFrame:
    """Backtest full target snapshots on the supplied daily return calendar.

    The filtered window starts in cash. A target on t earns the return at
    t + execution_lag sessions and is carried until replaced. An omitted
    symbol in a new snapshot has weight zero. This fixed-weight model charges
    cost_rate times the sum of absolute target changes, without drift costs.
    The equal-weight benchmark uses all symbols (including unchanged prices)
    and has no costs. Supply a complete panel with no warm-up rows.
    """
    if (
        isinstance(execution_lag, bool)
        or not isinstance(execution_lag, (int, np.integer))
        or execution_lag < 1
    ):
        raise ValueError("execution_lag must be a positive integer")
    if not np.isfinite(cost_rate) or cost_rate < 0:
        raise ValueError("cost_rate must be finite and nonnegative")
    frame = _filter_by_date_range(
        frame,
        date_col=date_col,
        start_date=start_date,
        end_date=end_date,
    )
    weights = _filter_by_date_range(
        weights,
        date_col=date_col,
        start_date=start_date,
        end_date=end_date,
    )
    if weights.empty:
        raise RuntimeError("weights is empty; no valid trading dates")

    if frame.empty:
        raise ValueError("No returns in the requested window")
    keys = [date_col, symbol_col]
    for table, value in ((frame, ret_col), (weights, "target_w")):
        if table[keys].isna().any().any() or table.duplicated(keys).any():
            raise ValueError(f"{value} requires unique, non-null date and symbol keys")
        if not np.isfinite(table[value].to_numpy(dtype=float, na_value=np.nan)).all():
            raise ValueError(f"Missing or non-finite {value}")

    ret_pivot = frame.pivot(index=date_col, columns=symbol_col, values=ret_col).sort_index()
    dates = pd.to_datetime(ret_pivot.index)
    if not dates.is_monotonic_increasing or dates.has_duplicates:
        raise ValueError("Return calendar must have unambiguous chronological dates")
    if ret_pivot.isna().any().any():
        raise ValueError("Missing returns in the date/symbol panel")
    targets = weights.pivot(index=date_col, columns=symbol_col, values="target_w")
    if not targets.index.isin(ret_pivot.index).all():
        raise ValueError("Target dates outside return calendar")
    if not targets.columns.isin(ret_pivot.columns).all():
        raise ValueError("Target symbols missing from return panel")
    snapshots = targets.reindex(columns=ret_pivot.columns).fillna(0.0)
    daily = snapshots.reindex(ret_pivot.index).ffill().fillna(0.0)
    exec_w = daily.shift(execution_lag, fill_value=0.0)

    gross_ret = (exec_w * ret_pivot).sum(axis=1)
    turnover = exec_w.diff().abs().sum(axis=1)
    if len(turnover) > 0:
        turnover.iloc[0] = exec_w.iloc[0].abs().sum()
    cost = turnover * cost_rate
    net_ret = gross_ret - cost

    equity = (1.0 + net_ret).cumprod()
    drawdown = equity / equity.cummax() - 1.0

    bench_ret = ret_pivot.mean(axis=1)
    bench_equity = (1.0 + bench_ret).cumprod()

    return pd.DataFrame(
        {
            "gross_ret": gross_ret,
            "cost": cost,
            "net_ret": net_ret,
            "turnover": turnover,
            "equity": equity,
            "drawdown": drawdown,
            "bench_ret": bench_ret,
            "bench_equity": bench_equity,
        }
    )


def perf_stats(
    ret: pd.Series,
    equity: pd.Series,
    *,
    annualization: int = 252,
) -> dict[str, float]:
    """Use initial wealth of one, compounded annual return and zero-rate arithmetic Sharpe."""
    if not ret.index.equals(equity.index):
        raise ValueError("Returns and equity must have matching dates")
    if (
        not np.isfinite(ret.to_numpy(dtype=float, na_value=np.nan)).all()
        or not np.isfinite(equity.to_numpy(dtype=float, na_value=np.nan)).all()
    ):
        raise ValueError("Returns and equity must be finite")
    if (
        isinstance(annualization, bool)
        or not isinstance(annualization, (int, np.integer))
        or annualization <= 0
    ):
        raise ValueError("annualization must be a positive integer")
    if ret.empty:
        return {
            "total_return": np.nan,
            "annual_return": np.nan,
            "annual_vol": np.nan,
            "sharpe": np.nan,
            "max_drawdown": np.nan,
            "win_rate": np.nan,
        }

    total_return = float(equity.iloc[-1] - 1.0)
    annual_return = float((1.0 + total_return) ** (annualization / len(ret)) - 1.0)
    annual_vol = float(ret.std() * np.sqrt(annualization))
    sharpe = float(ret.mean() * annualization / annual_vol) if annual_vol > 0 else np.nan
    max_drawdown = float((equity / equity.cummax().clip(lower=1.0) - 1.0).min())
    win_rate = float((ret > 0).mean())
    return {
        "total_return": total_return,
        "annual_return": annual_return,
        "annual_vol": annual_vol,
        "sharpe": sharpe,
        "max_drawdown": max_drawdown,
        "win_rate": win_rate,
    }
