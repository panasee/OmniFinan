import numpy as np
import pandas as pd
import pytest

from omnifinan.research.validation import validate_factor


def _panel():
    days = pd.date_range("2024-04-01", periods=9, freq="D")
    switch_day = 4
    prices = {
        "A": [100, 100, 100, 110, 121, 110, 110, 110, 110],
        "B": [100, 100, 100, 100, 100, 90, 108, 108, 108],
    }
    rows = []
    for day, stamp in enumerate(days, start=1):
        for symbol, path in prices.items():
            close = path[day - 1]
            rows.append(
                {
                    "instrument_id": symbol,
                    "session_date": stamp.date().isoformat(),
                    "bar_start": stamp.tz_localize("UTC"),
                    "bar_end": stamp.tz_localize("UTC") + pd.Timedelta(days=1),
                    "price_basis": "trade",
                    "currency": "USDT",
                    "interval": "1d",
                    "is_final": True,
                    "high": close,
                    "low": close,
                    "close": close,
                    "volume": 100,
                    "signal": np.nan if day == 1 else float((symbol == "A") == (day < switch_day)),
                }
            )
    return pd.DataFrame(rows)


def _validate(bars, **kwargs):
    return validate_factor(
        bars,
        score_col="signal",
        split_date="2024-04-05",
        forward_horizon=1,
        cost_rate=0.01,
        **kwargs,
    )


def test_continuous_hold_and_cost_on_execution_close():
    study = _validate(_panel().sample(frac=1, random_state=7))
    # Apr 2 signal selects A. Enter Apr 3 close. Apr 4 signal selects B,
    # switch Apr 5 close. The Apr 5 return is still earned on A.
    daily = study.daily
    assert daily.index[0] == pd.Timestamp("2024-04-03")
    np.testing.assert_allclose(daily["turnover"], [1, 0, 2, 0, 0, 0, 0])
    np.testing.assert_allclose(daily["net_ret"], [-0.01, 0.1, 0.08, -0.1, 0.2, 0, 0])
    assert daily.loc["2024-04-05", "bench_ret"] == pytest.approx(0.05)
    stats = study.summary
    assert stats.loc["in_sample", "total_return"] == pytest.approx(0.99 * 1.1 - 1)
    assert stats.loc["in_sample", "max_drawdown"] == pytest.approx(-0.01)
    test = stats.loc["out_of_sample"]
    assert test["total_return"] == pytest.approx(1.08 * 0.9 * 1.2 - 1)
    assert test["cost_sum"] == pytest.approx(0.02)
    assert test["benchmark_return"] == pytest.approx(1.05 * (110 / 121 + 0.9) / 2 * 1.1 - 1)
    assert daily.iloc[-1]["equity"] == pytest.approx(0.99 * 1.1 * 1.08 * 0.9 * 1.2)


@pytest.mark.parametrize("name", ["next_close", "FWD_RET_1", "future_return", "ret_label_z"])
def test_validation_rejects_forward_score_aliases(name):
    bars = _panel()
    bars[name] = bars.groupby("instrument_id")["close"].shift(-2)
    with pytest.raises(ValueError, match="forward label"):
        validate_factor(bars, score_col=name, split_date="2024-04-05", forward_horizon=1)


@pytest.mark.parametrize("basis", ["mark", "index"])
def test_validation_rejects_nontradable_prices(basis):
    with pytest.raises(ValueError, match="execution prices"):
        _validate(_panel().assign(price_basis=basis))


def test_unsigned_execution_lag_cannot_wrap_the_clock_backwards():
    expected = _validate(_panel(), execution_lag=2)
    actual = _validate(_panel(), execution_lag=np.uint8(2))
    pd.testing.assert_frame_equal(actual.targets, expected.targets)
    pd.testing.assert_frame_equal(actual.labels, expected.labels)


def test_purge_labels_crossing_cutoff_and_align_entry_to_execution():
    study = _validate(_panel())
    train = study.labels.loc[study.labels["sample"] == "in_sample"]
    assert train["session_date"].dt.day.tolist() == [2, 2]
    assert train["entry_date"].dt.day.tolist() == [3, 3]
    assert train["label_end"].dt.day.tolist() == [4, 4]
    assert train.set_index("instrument_id").at["A", "forward_return"] == pytest.approx(0.1)
    # The last training signals still trade. Only their forward labels are purged.
    assert study.targets["session_date"].dt.day.tolist() == [2, 3, 4, 5, 6, 7]
    assert study.summary.loc["in_sample", "rank_ic"] == pytest.approx(1)
    assert study.summary.loc["out_of_sample", "ic_days"] == 1


def test_future_price_changes_do_not_rewrite_training_or_prior_signals():
    bars = _panel()
    base = _validate(bars)
    bars.loc[bars["session_date"] >= "2024-04-05", "close"] *= 2
    revised = _validate(bars)
    pd.testing.assert_series_equal(base.summary.loc["in_sample"], revised.summary.loc["in_sample"])
    pd.testing.assert_frame_equal(base.targets, revised.targets)
    assert (
        base.summary.loc["out_of_sample", "total_return"]
        != revised.summary.loc["out_of_sample", "total_return"]
    )


def test_score_at_first_close_does_not_require_a_previous_return():
    bars = _panel()
    bars.loc[bars.session_date == "2024-04-01", "signal"] = [0.0, 1.0]
    study = _validate(bars)
    first = study.targets.iloc[0]
    assert first.instrument_id == "B"
    assert first.session_date == pd.Timestamp("2024-04-01")
    assert first.execution_date == pd.Timestamp("2024-04-02")
    assert study.daily["turnover"].iloc[:2].tolist() == [1.0, 2.0]
    assert study.daily["net_ret"].iloc[:2].tolist() == pytest.approx([-0.01, -0.02])


def test_previous_holding_survives_sparse_signals_at_test_boundary():
    bars = _panel()
    bars.loc[bars["session_date"].isin(["2024-04-04", "2024-04-05"]), "signal"] = np.nan
    daily = _validate(bars).daily
    assert daily.loc["2024-04-05", "net_ret"] == pytest.approx(0.1)
    assert daily.loc["2024-04-06", "net_ret"] == pytest.approx(110 / 121 - 1)
    assert daily.loc["2024-04-07", "cost"] == pytest.approx(0.02)


def test_builtin_factor_and_longer_lag():
    study = validate_factor(
        _panel(), score_col="ret_1", split_date="2024-04-06", forward_horizon=1, execution_lag=3
    )
    assert study.targets["execution_date"].iloc[0] == pd.Timestamp("2024-04-04")
    assert study.daily.index[0] == pd.Timestamp("2024-04-04")
    assert study.daily.iloc[0]["gross_ret"] == 0
    assert study.labels["label_end"].min() == pd.Timestamp("2024-04-05")


def test_invalid_split_or_leakage_and_incomplete_samples_fail():
    with pytest.raises(ValueError, match="complete aligned"):
        _validate(_panel().drop(index=0))
    with pytest.raises(ValueError, match="execution_lag"):
        _validate(_panel(), execution_lag=1)
    with pytest.raises(ValueError, match="forward label"):
        validate_factor(_panel(), score_col="fwd_ret_1", split_date="2024-04-05", forward_horizon=1)
    with pytest.raises(ValueError, match="out_of_sample"):
        validate_factor(_panel(), score_col="ret_1", split_date="2024-04-08", forward_horizon=1)
    with pytest.raises(ValueError, match="in_sample"):
        validate_factor(_panel(), score_col="ret_1", split_date="2024-04-04", forward_horizon=1)


def test_one_intraday_bar_per_session_mixed_currency_and_unsynced_opens_fail():
    bars = _panel()
    intraday = bars.assign(interval="5m", bar_end=bars["bar_start"] + pd.Timedelta(minutes=5))
    with pytest.raises(ValueError, match="interval"):
        _validate(intraday)
    with pytest.raises(ValueError, match="currency"):
        _validate(bars.assign(currency=np.where(bars.instrument_id == "A", "USD", "USDT")))
    bars.loc[1, "bar_start"] += pd.Timedelta(minutes=3)
    with pytest.raises(ValueError, match="complete aligned"):
        _validate(bars)
