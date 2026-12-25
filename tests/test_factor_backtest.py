import numpy as np
import pandas as pd
import pytest

from omnifinan.analysis import factor_backtest, factor_mining
from omnifinan.analysis.factor_backtest import (
    build_cross_sectional_weights,
    perf_stats,
    run_daily_backtest,
)


def _mock_factor_frame() -> pd.DataFrame:
    dates = pd.date_range("2025-01-01", periods=40, freq="B")
    symbols = ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF", "GGG", "HHH"]
    rows = []
    rng = np.random.default_rng(11)
    for d in dates:
        for i, s in enumerate(symbols):
            rows.append(
                {
                    "date": d,
                    "symbol": s,
                    "ret_1": float(rng.normal(0.0005, 0.01)),
                    "score": float(i + rng.normal(0, 0.2)),
                }
            )
    return pd.DataFrame(rows)


def test_build_cross_sectional_weights_has_targets():
    frame = _mock_factor_frame()
    w = build_cross_sectional_weights(
        frame,
        score_col="score",
        quantile=0.25,
        min_universe=8,
        long_short=True,
    )
    assert not w.empty
    assert {"date", "symbol", "target_w"}.issubset(w.columns)


@pytest.mark.parametrize("module", [factor_backtest, factor_mining])
def test_date_bounds_are_inclusive_and_preserve_existing_labels(module):
    frame = pd.DataFrame({"d": pd.date_range("2024-01-01", periods=4)}, index=[8, 3, 8, 4])
    filtered = module._filter_by_date_range(
        frame, date_col="d", start_date="2024-01-02", end_date="2024-01-03"
    )
    pd.testing.assert_frame_equal(filtered, frame.iloc[1:3])


def test_numeric_text_scores_rank_numerically():
    frame, _ = _sparse_targets()
    targets = build_cross_sectional_weights(
        frame.assign(score=["10", "2"] * 4), score_col="score", min_universe=2, long_short=False
    )
    assert targets.symbol.tolist() == ["A"] * 4


@pytest.mark.parametrize(
    "settings", [{"long_short": "false"}, {"long_short": False, "quantile": True}]
)
def test_weight_parameters_reject_accidental_truthiness(settings):
    frame, _ = _sparse_targets()
    with pytest.raises(ValueError):
        build_cross_sectional_weights(frame, score_col="ret_1", min_universe=2, **settings)


@pytest.mark.parametrize(
    "fields",
    [{"score_col": "fwd_ret_1"}, {"score_col": "ret_1", "ret_col": "fwd_ret_1"}],
)
def test_forward_label_cannot_rank_or_determine_eligibility(fields):
    frame, _ = _sparse_targets()
    with pytest.raises(ValueError, match="forward label"):
        build_cross_sectional_weights(frame.assign(fwd_ret_1=0.2), min_universe=2, **fields)


def test_run_daily_backtest_outputs_core_columns():
    frame = _mock_factor_frame()
    w = build_cross_sectional_weights(
        frame,
        score_col="score",
        quantile=0.25,
        min_universe=8,
        long_short=True,
    )
    bt = run_daily_backtest(frame, w, cost_rate=0.001)
    assert not bt.empty
    assert {
        "gross_ret",
        "cost",
        "net_ret",
        "turnover",
        "equity",
        "drawdown",
        "bench_ret",
        "bench_equity",
    }.issubset(bt.columns)


def _sparse_targets():
    frame = pd.DataFrame(
        {
            "date": [1, 1, 2, 2, 3, 3, 4, 4],
            "symbol": ["A", "B"] * 4,
            "ret_1": [0.1, 0.0] * 4,
        }
    )
    weights = pd.DataFrame({"date": [1, 3], "symbol": ["A", "B"], "target_w": 1.0})
    return frame, weights


def test_sparse_schedule_uses_return_calendar_and_keeps_flat_benchmark_members():
    frame, weights = _sparse_targets()
    bt = run_daily_backtest(frame, weights, cost_rate=0.01)
    assert bt.index.tolist() == [1, 2, 3, 4]
    np.testing.assert_allclose(bt["bench_ret"], 0.05)
    np.testing.assert_allclose(bt["gross_ret"], [0, 0.1, 0.1, 0])
    np.testing.assert_allclose(bt["turnover"], [0, 1, 0, 2])
    np.testing.assert_allclose(bt["net_ret"], [0, 0.09, 0.1, -0.02])
    lagged = run_daily_backtest(frame, weights, execution_lag=2)
    np.testing.assert_allclose(lagged["gross_ret"], [0, 0, 0.1, 0.1])


def test_incomplete_returns_or_unmatched_targets_are_rejected():
    frame, weights = _sparse_targets()
    with pytest.raises(ValueError, match="Missing returns"):
        run_daily_backtest(frame.drop(index=2), weights)
    with pytest.raises(ValueError, match="ret_1"):
        run_daily_backtest(frame.assign(ret_1=np.nan), weights)
    with pytest.raises(ValueError, match="target_w"):
        run_daily_backtest(frame, weights.assign(target_w=np.inf))
    with pytest.raises(ValueError, match="calendar"):
        run_daily_backtest(frame, weights.assign(date=[1, 5]))
    with pytest.raises(ValueError, match="symbols"):
        run_daily_backtest(frame, weights.assign(symbol="C"))
    with pytest.raises(ValueError, match="unique"):
        run_daily_backtest(frame, pd.concat([weights, weights]))


@pytest.mark.parametrize("lag", [0, -1, 1.5, True])
def test_invalid_lag_raises(lag):
    frame, weights = _sparse_targets()
    with pytest.raises(ValueError, match="execution_lag"):
        run_daily_backtest(frame, weights, execution_lag=lag)


def test_invalid_cost_and_overlapping_quantiles_raise():
    frame, weights = _sparse_targets()
    with pytest.raises(ValueError, match="cost_rate"):
        run_daily_backtest(frame, weights, cost_rate=-0.1)
    with pytest.raises(ValueError, match="quantile"):
        build_cross_sectional_weights(frame, score_col="ret_1", quantile=0.6)


def test_sharpe_uses_annualized_arithmetic_mean():
    ret = pd.Series([0.02, -0.01, 0.03])
    stats = perf_stats(ret, (1 + ret).cumprod())
    assert stats["sharpe"] == pytest.approx(np.sqrt(252) * ret.mean() / ret.std())


def test_drawdown_includes_opening_cost_before_first_return():
    ret = pd.Series([-0.001, -0.1, 0.05])
    stats = perf_stats(ret, (1 + ret).cumprod())
    assert stats["max_drawdown"] == pytest.approx(0.999 * 0.9 - 1)


def test_perf_stats_returns_numeric_summary():
    frame = _mock_factor_frame()
    w = build_cross_sectional_weights(frame, score_col="score", quantile=0.25, min_universe=8)
    bt = run_daily_backtest(frame, w)
    stats = perf_stats(bt["net_ret"], bt["equity"])
    assert {
        "total_return",
        "annual_return",
        "annual_vol",
        "sharpe",
        "max_drawdown",
        "win_rate",
    }.issubset(stats.keys())
