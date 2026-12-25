import numpy as np
import pandas as pd
import pytest

from omnifinan.research.monitor import market_monitor


def _bars():
    rows = []
    for symbol, prices, volumes in [
        ("A", [100, 100, 120, 150, 75], [7, 10, 20, 45, 15]),
        ("B", [100, 100, 100, 100, 110], [0, 0, 0, 20, 40]),
        ("C", [100, 100, 100, 90, 90], [4, 4, 4, 4, 4]),
    ]:
        for index, close in enumerate(prices):
            end = pd.Timestamp("2024-04-01T20:00Z") + pd.Timedelta(days=index)
            rows.append(
                {
                    "instrument_id": symbol,
                    "bar_start": end - pd.Timedelta(hours=6, minutes=30),
                    "bar_end": end,
                    "interval": "1d",
                    "is_final": True,
                    "currency": "USD",
                    "session_date": end.date().isoformat(),
                    "volume_unit": "shares",
                    "source": "yahoo",
                    "price_basis": "split_adjusted",
                    "close": close,
                    "high": close + 10,
                    "volume": volumes[index],
                }
            )
    return pd.DataFrame(rows).sample(frac=1, random_state=31)


def test_metrics_use_only_prior_history_and_include_flat_members():
    bars = _bars()
    before = bars.copy()
    result = market_monitor(bars, window=2, annualization=2)
    pd.testing.assert_frame_equal(bars, before)
    assert result.metrics["instrument_id"].tolist() == ["A", "B", "C", "A", "B", "C"]
    a = result.metrics.iloc[0]
    # Prior returns [0, .2], volumes [10, 20], highs [110, 130].
    assert a["ret_1"] == pytest.approx(0.25)
    assert a["relative_volume"] == pytest.approx(3)
    assert a["realized_vol"] == pytest.approx(0.2)
    assert a["return_z"] == pytest.approx(0.15 / np.sqrt(0.02))
    assert a["vs_high"] == pytest.approx(150 / 130 - 1)
    first = result.internals.iloc[0]
    assert first["advances"] == first["declines"] == first["unchanged"] == 1
    assert first["advance_fraction"] == first["above_ma_fraction"] == pytest.approx(1 / 3)
    assert result.hits.empty
    assert result.hits.columns.tolist() == [
        "bar_end",
        "instrument_id",
        "metric",
        "value",
        "operator",
        "threshold",
    ]


def test_no_future_bar_changes_past_outputs():
    bars = _bars()
    full = market_monitor(bars, window=2)
    prior = market_monitor(bars.loc[bars.bar_end < bars.bar_end.max()], window=2)
    pd.testing.assert_frame_equal(full.metrics.head(3), prior.metrics)
    pd.testing.assert_frame_equal(full.internals.head(1), prior.internals)


def test_equal_compounded_returns_do_not_trigger_rounding_noise_alerts():
    frame = _bars().query("instrument_id == 'A'").sort_values("bar_end")
    # The first three changes are all 10 percent to the precision of the prices.
    frame = frame.assign(close=[100, 110, 121, 133.1, 142], high=150)
    result = market_monitor(frame, window=2, thresholds={"return_z": ("<", -3)})
    assert result.metrics.return_z.isna().all()
    assert result.metrics.realized_vol.eq(0).all()
    assert result.hits.empty
    # A small but observable change in the history still yields a valid z-score.
    frame.loc[frame.index[-2], "close"] += 0.0001
    assert np.isfinite(market_monitor(frame, window=2).metrics.iloc[-1].return_z)


def test_price_thresholds_respect_inclusive_and_strict_operators():
    frame = _bars().query("instrument_id == 'A'").sort_values("bar_end")
    frame = frame.assign(close=[100, 100, 100, 120, 132], high=[100, 100, 100, 120, 132])
    out = market_monitor(frame, window=2, thresholds={"ret_1": (">=", 0.2), "vs_high": (">", 0.1)})
    assert out.hits.metric.tolist() == ["ret_1", "vs_high"]
    assert out.hits.bar_end.eq(frame.bar_end.iloc[3]).all()


def test_hits_obey_thresholds_and_skip_unavailable_ratios():
    out = market_monitor(
        _bars(),
        window=2,
        thresholds={"relative_volume": (">=", 3), "ret_1": ("<", -0.25), "return_z": (">", 5)},
    )
    b = out.metrics.iloc[1]
    assert b["realized_vol"] == 0
    assert pd.isna(b["return_z"]) and pd.isna(b["relative_volume"])
    assert out.hits["instrument_id"].tolist() == ["A", "A", "B"]
    assert out.hits["metric"].tolist() == ["relative_volume", "ret_1", "relative_volume"]
    assert out.hits["value"].tolist() == pytest.approx([3, -0.5, 4])
    none = market_monitor(_bars(), window=2, thresholds={"ret_1": (">", 1)})
    assert none.hits.empty and none.hits.columns.equals(out.hits.columns)


@pytest.mark.parametrize(
    ("column", "value", "reason"),
    [
        ("currency", "EUR", "currency"),
        ("price_basis", "trade", "price basis"),
        ("session_date", "2024-04-30", "session dates"),
        ("volume_unit", "contracts", "volume unit"),
        ("interval", "1h", "daily"),
        ("source", "other", "source"),
        ("volume", np.nan, "volume"),
        ("high", np.nan, "high"),
        ("is_final", False, "final"),
        ("bar_start", pd.Timestamp("2024-04-01T14:30Z"), "opens"),
    ],
)
def test_incompatible_or_missing_data_raises(column, value, reason):
    bars = _bars()
    bars.loc[0, column] = value
    with pytest.raises(ValueError, match=reason):
        market_monitor(bars, window=2)


def test_unaligned_calendar_or_insufficient_baseline_raises():
    with pytest.raises(ValueError, match="aligned"):
        market_monitor(_bars().drop(index=3), window=2)
    with pytest.raises(ValueError, match="at least 22"):
        market_monitor(_bars())
    with pytest.raises(ValueError, match="at least 257"):
        market_monitor(_bars(), window=np.uint8(255))
    with pytest.raises(ValueError, match="volatility"):
        market_monitor(_bars(), window=1)


@pytest.mark.parametrize(
    "rule", [{"unknown": (">", 1)}, {"ret_1": ("<=", np.nan)}, {"ret_1": ("x", 1)}, {"ret_1": 2}]
)
def test_malformed_thresholds_fail(rule):
    with pytest.raises(ValueError):
        market_monitor(_bars(), window=2, thresholds=rule)
