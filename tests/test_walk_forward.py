import json

import numpy as np
import pandas as pd
import pytest

from omnifinan import catalog, research

_RULES = {"right": {"score_col": "right"}, "left": {"score_col": "left"}}


def _bars():
    rows = []
    days = pd.date_range("2024-01-01", periods=11, tz="UTC")
    for name, changes in {
        "A": [0, 0, 0.10, 0.10, 0.50, -0.10, -0.10, 0.50, 0.10, 0.10, 0.50],
        "B": [0, 0, 0, 0, -0.20, 0.10, 0.10, -0.20, -0.10, -0.10, -0.20],
    }.items():
        for day, price in zip(days, 100 * np.cumprod(1 + np.array(changes)), strict=True):
            rows.append(
                dict(
                    session_date=day.date().isoformat(),
                    bar_start=day,
                    bar_end=day + pd.Timedelta(days=1),
                    instrument_id=name,
                    interval="1d",
                    price_basis="trade",
                    is_final=True,
                    high=price,
                    low=price,
                    close=price,
                    volume=100,
                    left=float(name == "A"),
                    right=float(name == "B"),
                )
            )
    return pd.DataFrame(rows)


def _run(bars, candidates=_RULES, *, lag=2):
    return research.walk_forward(
        bars, candidates, train_sessions=3, test_sessions=3, cost_rate=0.01, execution_lag=lag
    )


def test_training_winner_can_finish_last_and_both_trades_cost_money():
    study = _run(_bars().sample(frac=1, random_state=20))
    winners = study.trials.loc[study.trials.selected]
    assert winners.candidate.tolist() == ["left", "right"]
    assert winners.train_start.dt.day.tolist() == [2, 5]
    assert winners.train_end.dt.day.tolist() == [4, 7]
    assert winners.test_start.dt.day.tolist() == [5, 8]
    assert winners.test_end.dt.day.tolist() == [7, 10]
    assert winners.test_rank.tolist() == [2, 2]
    assert winners.test_vs_median.lt(0).all()
    assert winners.train_return.tolist() == pytest.approx([0.99 * 1.1 * 1.09 - 1] * 2)
    assert winners.test_return.tolist() == pytest.approx([0.99 * 0.9 * 0.89 - 1] * 2)
    assert study.targets.session_date.dt.day.tolist() == [4, 5, 7, 8]
    assert study.targets.execution_date.dt.day.tolist() == [5, 6, 8, 9]
    assert study.targets.instrument_id.tolist() == ["A", "A", "B", "B"]
    assert study.daily.index.day.tolist() == [5, 6, 7, 8, 9, 10]
    assert study.daily.turnover.tolist() == [1, 0, 1] * 2
    assert study.daily.net_ret.tolist() == pytest.approx([-0.01, -0.1, -0.11] * 2)
    assert study.daily.bench_ret.tolist() == pytest.approx([0] * 6)
    selected = study.summary.loc[study.summary.selection == "train_winner"].iloc[0]
    assert selected.test_return == pytest.approx((0.99 * 0.9 * 0.89) ** 2 - 1)
    assert selected.test_return == pytest.approx(study.daily.equity.iloc[-1] - 1)
    assert selected.test_below_median_count == len(winners)
    assert selected.unused_sessions == 1
    assert not study.daily.index.has_duplicates
    assert set(study.summary.candidate.dropna()) == set(_RULES)


def test_holdout_tracks_a_predeclared_loser_without_changing_training_or_trials():
    bars = _bars()
    holdout = ("2024-01-05", "2024-01-08")
    default = research.walk_forward(bars, _RULES, holdout=holdout, cost_rate=0.01)
    fixed = research.walk_forward(
        bars, _RULES, holdout=holdout, path_candidate="right", cost_rate=0.01
    )
    pd.testing.assert_frame_equal(fixed.summary, default.summary)
    pd.testing.assert_frame_equal(fixed.trials, default.trials)
    pd.testing.assert_frame_equal(default.trials, _run(bars).trials.iloc[:2])
    assert default.daily.candidate.eq("left").all()
    assert fixed.daily.candidate.eq("right").all()
    assert fixed.targets.candidate.eq("right").all()
    assert fixed.targets.instrument_id.tolist() == ["B", "B"]
    assert fixed.daily.index.day.tolist() == [5, 6, 7]
    assert fixed.daily.net_ret.tolist() == pytest.approx([-0.01, 0.10, 0.09])
    assert fixed.summary.unused_sessions.eq(4).all()
    trial = fixed.trials.set_index("candidate").loc["right"]
    assert not trial.selected
    assert trial.test_return == pytest.approx(fixed.daily.equity.iloc[-1] - 1)
    assert trial.test_cost_sum == pytest.approx(fixed.daily.cost.sum())
    assert trial.test_max_drawdown == pytest.approx(fixed.daily.drawdown.min())


def test_rolling_fixed_path_spans_folds_and_preserves_winners():
    bars = _bars()
    result = research.walk_forward(
        bars, _RULES, train_sessions=3, test_sessions=3, path_candidate="right", cost_rate=0.01
    )
    pd.testing.assert_frame_equal(result.trials, _run(bars).trials)
    assert result.daily.candidate.eq("right").all()
    assert result.targets.instrument_id.eq("B").all()
    row = result.summary.loc[result.summary.candidate == "right"].iloc[0]
    assert result.daily.equity.iloc[-1] - 1 == pytest.approx(row.test_return)


def test_holdout_respects_calendar_boundaries_lag_and_warmup():
    bars = _bars()
    bars.loc[bars.session_date == "2024-01-01", "left"] = np.nan
    bars = bars.loc[bars.session_date != "2024-01-08"]
    result = research.walk_forward(
        bars, _RULES, holdout=("2024-01-08", "2024-01-12"), execution_lag=3
    )
    assert result.trials.train_start.eq(pd.Timestamp("2024-01-04")).all()
    assert result.trials.train_end.eq(pd.Timestamp("2024-01-06")).all()
    assert result.daily.index.day.tolist() == [9, 10, 11]
    assert result.targets.session_date.dt.day.tolist() == [6, 7]
    assert result.targets.execution_date.dt.day.tolist() == [9, 10]
    assert result.summary.unused_sessions.eq(0).all()


@pytest.mark.parametrize(
    ("options", "reason"),
    [
        ({"holdout": ("2024-01-05", "2024-01-08"), "test_sessions": 3}, "combine"),
        ({"holdout": ("2024-01-05", "2024-01-05")}, "precede"),
        ({"holdout": ("2024-01-05T00:00Z", "2024-01-08")}, "YYYY-MM-DD"),
        ({"holdout": ("20240105", "2024-01-08")}, "YYYY-MM-DD"),
        ({"holdout": ["2024-01-05"]}, "dates"),
        ({"holdout": ("2024-01-01", "2024-01-08")}, "Insufficient"),
        ({"holdout": ("2024-01-07", "2024-01-08")}, "Insufficient"),
        ({"holdout": ("2024-01-07", "2024-02-01")}, "through"),
        ({"train_sessions": 3}, "two sessions"),
        ({"train_sessions": 3, "test_sessions": 3, "path_candidate": "typo"}, "path_candidate"),
    ],
)
def test_invalid_holdout_or_path_raises(options, reason):
    with pytest.raises(ValueError, match=reason):
        research.walk_forward(_bars(), _RULES, **options)


def test_unsigned_lag_matches_python_integer_in_all_folds():
    bars = _bars()
    expected = _run(bars, lag=2)
    actual = _run(bars, lag=np.uint8(2))
    pd.testing.assert_frame_equal(actual.targets, expected.targets)
    pd.testing.assert_frame_equal(actual.daily, expected.daily)


@pytest.mark.parametrize(("train", "test"), [(255, 4), (4, 255)])
def test_unsigned_session_counts_do_not_wrap_block_boundaries(train, test):
    days = pd.date_range("2024-01-01", periods=train + test + 1, tz="UTC")
    pair = _bars().drop_duplicates("instrument_id")
    bars = pd.concat([pair] * len(days), ignore_index=True)
    bars["session_date"] = days.tz_localize(None).repeat(len(pair))
    bars["bar_start"] = days.repeat(len(pair))
    bars["bar_end"] = bars.bar_start + pd.Timedelta(days=1)
    result = research.walk_forward(
        bars,
        {"rule": {"score_col": "left"}},
        train_sessions=np.uint8(train),
        test_sessions=np.uint8(test),
    )
    assert result.daily.index.tolist() == days.tz_localize(None)[-test:].tolist()


def test_unsigned_regime_window_preserves_prior_close_classification():
    bars = _bars()
    study, market = _run(bars), bars.loc[bars.instrument_id == "A"]
    expected = research.regime_performance(study, market, window=2, vol_threshold=0.1)
    actual = research.regime_performance(study, market, window=np.uint64(2), vol_threshold=0.1)
    pd.testing.assert_frame_equal(actual.daily, expected.daily)


def test_no_test_outcome_can_select_its_own_candidate_or_rewrite_training():
    bars = _bars()
    original = _run(bars)
    altered = bars.copy()
    altered.loc[(bars.session_date >= "2024-01-06") & (bars.instrument_id == "A"), "close"] *= 2
    changed = _run(altered)
    cols = ["candidate", "selected", *original.trials.filter(regex="^train_").columns]
    pd.testing.assert_frame_equal(
        original.trials.loc[original.trials.fold == 1, cols],
        changed.trials.loc[changed.trials.fold == 1, cols],
    )
    assert original.trials.iloc[0].test_return != changed.trials.iloc[0].test_return
    prefix = _run(bars[bars.session_date <= "2024-01-07"])
    pd.testing.assert_frame_equal(original.daily.iloc[:3], prefix.daily)
    pd.testing.assert_frame_equal(original.trials.iloc[:2], prefix.trials)


def test_lag_ties_sparse_scores_and_roundtrip_costs():
    bars = _bars().assign(close=100)
    delayed = _run(bars, lag=3)
    winner = delayed.trials.loc[delayed.trials.selected].iloc[0]
    assert winner.candidate == "left"
    assert winner.train_end == pd.Timestamp("2024-01-05")
    assert winner.test_start == pd.Timestamp("2024-01-07")
    assert delayed.targets.iloc[0].session_date == winner.train_end
    bars.loc[bars.session_date == "2024-01-05", "left"] = np.nan
    single = _run(bars, {"ls": {"score_col": "left", "long_short": True}})
    assert single.daily.turnover.tolist() == [2, 0, 2] * 2
    assert single.daily.net_ret.tolist() == pytest.approx([-0.02, 0, -0.02] * 2)
    bars.loc[bars.session_date == "2024-01-04", "left"] = np.nan
    with pytest.raises(ValueError, match="No executable left"):
        _run(bars)


@pytest.mark.parametrize(
    ("candidates", "reason"),
    [
        ({}, "named candidate"),
        ({"a": {"score_col": "left", "cost": 0.05}}, "Expected score_col"),
        ({"a": {"score_col": "left"}, "b": {"score_col": "left", "quantile": 0.2}}, "Duplicate"),
        ({"a": {"score_col": "fwd_ret_1"}}, "forward label"),
        ({"a": {"score_col": "missing"}}, "numeric score"),
        ({"a": {"score_col": "left", "long_short": "false"}}, "boolean"),
    ],
)
def test_invalid_candidates_are_never_dropped(candidates, reason):
    with pytest.raises(ValueError, match=reason):
        _run(_bars(), candidates)


def test_invalid_windows_and_incomplete_panel_fail():
    bars = _bars()
    with pytest.raises(ValueError, match="execution_lag"):
        _run(bars, lag=1)
    with pytest.raises(ValueError, match="full training"):
        _run(bars[bars.session_date < "2024-01-07"])
    with pytest.raises(ValueError, match="aligned"):
        _run(bars.drop(index=1))
    with pytest.raises(ValueError, match="execution prices"):
        _run(bars.assign(price_basis="mark"))
    with pytest.raises(ValueError, match="two sessions"):
        research.walk_forward(bars, _RULES, train_sessions=2, test_sessions=True)


def test_regime_uses_only_prior_returns_and_preserves_daily_accounting():
    bars = _bars()
    study = _run(bars)
    market = bars.loc[bars.instrument_id == "B"].copy()
    result = research.regime_performance(
        study, market, window=2, vol_threshold=0.1, annualization=1
    )
    first, second = result.daily.iloc[:2].itertuples(index=False)
    assert first.trend == "flat" and first.volatility == "low"
    assert first.state_at == pd.Timestamp("2024-01-05T00:00Z")
    assert second.trend == "down" and second.volatility == "high"
    assert second.prior_volatility == pytest.approx(np.std([0, -0.2], ddof=1))
    assert result.summary.sessions.sum() == len(study.daily)
    assert result.summary.cost_sum.sum() == pytest.approx(study.daily.cost.sum())
    assert (result.summary.net_vs_sample * result.summary.sessions).sum() == pytest.approx(0)
    assert result.daily.state_at.lt(result.daily.bar_end).all()
    assert result.summary["sample"].unique().tolist() == ["out_of_sample"]
    same = market.copy()
    same.loc[same.session_date >= "2024-01-06", "close"] *= 3
    revised = research.regime_performance(study, same, window=2, vol_threshold=0.1, annualization=1)
    pd.testing.assert_frame_equal(result.daily.iloc[:2], revised.daily.iloc[:2])


def test_regimes_preserve_warmup_and_samples_and_require_identical_clocks():
    bars = _bars()
    study = research.validate_factor(
        bars, score_col="left", forward_horizon=1, split_date="2024-01-06"
    )
    market = bars.loc[bars.instrument_id == "A"]
    groups = research.regime_performance(study, market, window=2, vol_threshold=0.2)
    assert set(groups.summary["sample"]) == {"in_sample", "out_of_sample"}
    assert groups.daily.trend.iloc[:2].tolist() == ["warmup", "warmup"]
    assert groups.daily.net_vs_sample.iloc[:2].isna().all()
    with pytest.raises(ValueError, match="strategy sessions"):
        research.regime_performance(study, market.drop(index=3), window=2, vol_threshold=0.2)
    with pytest.raises(ValueError, match="closing times"):
        research.regime_performance(
            study,
            market.assign(bar_end=market.bar_end - pd.Timedelta(minutes=1)),
            vol_threshold=0.2,
        )
    with pytest.raises(ValueError, match="vol_threshold"):
        research.regime_performance(study, market, vol_threshold=float("nan"))


def test_new_research_results_are_discoverable_and_json_safe():
    bars = _bars().assign(open=100, trigger=False)
    result = _run(bars)
    cases = {
        "walk_forward": result,
        "signal_study": research.signal_study(bars, signal_col="trigger"),
        "regime_performance": research.regime_performance(
            result, bars[bars.instrument_id == "B"], vol_threshold=0.2
        ),
    }
    for name, study in cases.items():
        preview = catalog.summarize(study, limit=3)
        assert list(preview["tables"]) == catalog.describe("research." + name)["result_fields"]
        json.dumps(preview, allow_nan=False)
