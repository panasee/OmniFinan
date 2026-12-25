import numpy as np
import pandas as pd
import pytest

from omnifinan.research.signal_study import signal_study


def _bars(name="A"):
    starts = pd.date_range("2024-01-01T14:30Z", periods=7)
    return pd.DataFrame(
        {
            "instrument_id": name,
            "bar_start": starts,
            "bar_end": starts + pd.Timedelta(hours=6, minutes=30),
            "interval": "1d",
            "price_basis": "split_adjusted",
            "is_final": True,
            "open": [10, 11, 13, 13, 10, 11, 7],
            "close": [10, 11, 13, 10, 9, 15, 7],
            "low": [9, 10, 13, 10, 8, 11, 6],
            "high": [11, 12, 14, 14, 11, 15, 7],
        }
    )


@pytest.mark.parametrize(
    ("signal", "positions", "levels"),
    [
        ("breakout", [2, 5], [12, 14]),
        ("breakdown", [4, 6], [10, 8]),
        ("support_touch", [3, 4], [10, 10]),
        ("resistance_touch", [3, 5], [14, 14]),
    ],
)
def test_prior_levels_skip_warmup_and_do_not_count_gaps_as_touches(signal, positions, levels):
    bars = _bars()
    result = signal_study(bars, signal=signal, window=2, periods=1)
    assert result.events.signal_at.tolist() == bars.bar_end.iloc[positions].tolist()
    assert result.events.level.tolist() == levels
    summary = result.summary.iloc[0]
    assert summary.known_count == len(bars) - 2
    assert summary.event_count == len(positions)
    # Entry is the next open, even after an overnight jump. No same-close returns.
    baseline = [10 / 13 - 1, 9 / 10 - 1, 15 / 11 - 1, 7 / 7 - 1]
    event_returns = [baseline[i - 2] for i in positions if i < len(bars) - 1]
    assert summary.baseline_count == len(baseline)
    assert summary.baseline_mean_return == pytest.approx(np.mean(baseline))
    assert summary.mean_return == pytest.approx(np.mean(event_returns))
    assert summary.incremental_return == pytest.approx(np.mean(event_returns) - np.mean(baseline))
    assert result.events.forward_return.dropna().tolist() == pytest.approx(event_returns)
    assert not result.events.overlaps.any()


def test_external_signal_next_open_overlap_chain_and_unfinished_entries():
    bars = (
        _bars()
        .drop(columns=["high", "low"])
        .assign(
            open=[100, 10, 90, 100, 100, 100, 110],
            close=[100, 110, 120, 99, 90, 100, 110],
            cross=pd.array([None, True, True, True, False, True, True], dtype="boolean"),
        )
    )
    study = signal_study(bars, signal_col="cross", periods=2)
    events, summary = study.events, study.summary.iloc[0]
    assert events.status.tolist() == ["complete"] * 3 + ["missing_exit", "missing_entry"]
    assert events.entry_at.iloc[0] == bars.bar_start.iloc[2]
    assert events.exit_at.iloc[0] == bars.bar_end.iloc[3]
    assert events.forward_return.iloc[:3].tolist() == pytest.approx([0.1, -0.1, 0])
    assert events.entry_at.iloc[-2] == bars.bar_start.iloc[-1]
    assert pd.isna(events.entry_at.iloc[-1])
    assert events.overlaps.iloc[:3].all()
    assert events.selected_nonoverlap.iloc[:3].tolist() == [True, False, True]
    assert (
        events.iloc[-2:][["overlaps", "selected_nonoverlap", "forward_return"]].isna().all().all()
    )
    assert (summary.complete_count, summary.overlap_count) == (3, 3)
    assert (summary.nonoverlap_count, summary.incomplete_count) == (2, 2)
    # Ignore the first unknown signal even though its hypothetical return was large.
    baseline = [0.1, -0.1, 0, 0.1]
    assert summary.baseline_count == len(baseline)
    assert summary.mean_return == pytest.approx(0)
    assert summary.baseline_mean_return == pytest.approx(np.mean(baseline))
    assert summary.incremental_return == pytest.approx(-0.025)
    assert summary.win_rate == pytest.approx(1 / 3)


def test_no_signals_or_no_exits_keep_schema_counts_and_missing_statistics():
    bars = _bars()
    cold = signal_study(bars, signal="breakout")
    none = signal_study(bars.assign(rule=False), signal_col="rule")
    last = bars.index[-2:]
    late = signal_study(bars.assign(rule=bars.index.isin(last)), signal_col="rule")
    assert cold.events.empty and none.events.empty
    assert cold.events.columns.equals(none.events.columns)
    assert late.events.columns.equals(none.events.columns)
    assert cold.summary.iloc[0].known_count == cold.summary.iloc[0].baseline_count == 0
    assert none.summary.iloc[0].baseline_count == len(bars) - 5
    assert late.summary.iloc[0].incomplete_count == len(late.events) == len(last)
    for result in (cold, none, late):
        row = result.summary.iloc[0]
        assert row.complete_count == row.nonoverlap_count == row.overlap_count == 0
        assert row[["mean_return", "win_rate", "incremental_return"]].isna().all()


def test_interleaved_instruments_with_duplicate_labels_do_not_share_events_or_baselines():
    stock = _bars()
    starts = pd.date_range("2024-02-01", freq="h", periods=7, tz="UTC")
    coin = _bars("BTC").assign(
        bar_start=starts, bar_end=starts + pd.Timedelta(hours=1), interval="1h", price_basis="trade"
    )
    coin.loc[3, "close"] = 14
    mixed = pd.concat([stock, coin]).sample(frac=1, random_state=7)
    mixed.index.name = "bar_end"
    original = mixed.copy()
    opts = dict(signal="breakout", window=2, periods=1)
    together = signal_study(mixed, **opts)
    pd.testing.assert_frame_equal(original, mixed)
    for table in ("summary", "events"):
        standalone = [getattr(signal_study(frame, **opts), table) for frame in (stock, coin)]
        pd.testing.assert_frame_equal(
            getattr(together, table), pd.concat(standalone, ignore_index=True)
        )
    assert together.events.entry_at.ge(together.events.signal_at).all()
    assert together.events.entry_at.eq(together.events.signal_at).any()


def test_future_prices_cannot_rewrite_signals_or_completed_outcomes():
    bars = _bars()
    opts = dict(signal="breakout", window=2, periods=2)
    before = signal_study(bars.iloc[:-1], **opts)
    after = signal_study(bars, **opts)
    pd.testing.assert_frame_equal(before.events.iloc[:1], after.events.iloc[:1])
    for field in ("signal_at", "level", "signal_close"):
        pd.testing.assert_series_equal(before.events[field], after.events[field])
    assert before.events.iloc[-1].status == "missing_entry"
    assert after.events.iloc[-1].status == "missing_exit"


def test_ambiguous_signals_ineligible_inputs_and_invalid_windows_are_rejected():
    bars = _bars().assign(rule=True, fwd_return=True, next_up=True)
    for params in (
        {},
        {"signal": "unknown"},
        {"signal": "breakout", "signal_col": "rule"},
        {"window": 2, "signal_col": "rule"},
        {"signal_col": "missing"},
        {"signal_col": "close"},
        {"signal_col": "fwd_return"},
        {"signal_col": "next_up"},
        {"signal": "breakdown", "window": True},
        {"signal_col": "rule", "periods": 0},
    ):
        with pytest.raises(ValueError):
            signal_study(bars, **params)
    with pytest.raises(ValueError, match="open"):
        signal_study(bars.assign(open=0), signal_col="rule")
    with pytest.raises(ValueError, match="open"):
        signal_study(bars.assign(open=1000), signal="support_touch")
    with pytest.raises(ValueError, match="final"):
        signal_study(bars.assign(is_final=False), signal_col="rule")
    with pytest.raises(ValueError, match="Duplicate"):
        signal_study(pd.concat([bars, bars]), signal_col="rule")


@pytest.mark.parametrize("basis", ["mark", "index"])
def test_reference_prices_cannot_be_used_for_execution(basis):
    with pytest.raises(ValueError, match="execution"):
        signal_study(_bars().assign(price_basis=basis), signal="breakout", window=2)
