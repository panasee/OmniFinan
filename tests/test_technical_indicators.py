import numpy as np
import pandas as pd
import pytest

from omnifinan.analysis import technical
from omnifinan.research.technicals import price_structure, technical_indicators


def _bars(prices, name="A", volumes=None):
    starts = pd.date_range("2024-01-01", periods=len(prices), tz="UTC")
    return pd.DataFrame(
        {
            "instrument_id": name,
            "bar_start": starts,
            "bar_end": starts + pd.Timedelta(days=1),
            "interval": "1d",
            "price_basis": "trade",
            "is_final": True,
            "high": prices,
            "low": prices,
            "close": prices,
            "volume": 10 if volumes is None else volumes,
        }
    )


def test_hand_computed_rolling_and_recursive_values_preserve_warm_up():
    bars = _bars([10, 12, 11, 11], volumes=[100, 20, 5, 30])
    out = technical_indicators(bars, window=2, period=2)
    assert out["obv"].tolist() == [0, 20, 15, 15]
    assert "ema" in out.iloc[0]["warmup"]
    assert pd.isna(out.iloc[0]["ema"])
    assert out.iloc[1]["sma"] == pytest.approx(11)
    assert out.iloc[1]["ema"] == pytest.approx(10 + 2 * 2 / 3)
    assert out.iloc[1]["bb_upper"] == pytest.approx(11 + 2 * np.sqrt(2))
    assert out.iloc[1]["bb_lower"] == pytest.approx(11 - 2 * np.sqrt(2))
    np.testing.assert_allclose(out["atr"].iloc[1:], [1, 1.5, 0.5])
    assert out.iloc[2]["rsi"] == pytest.approx(100 * 2 / 3)
    assert out.iloc[3]["rsi"] == 0
    assert "adx" in out.iloc[2]["warmup"]
    assert np.isfinite(out.iloc[3]["adx"])


def test_flat_windows_separate_zero_from_undefined_and_short_history():
    flat = 15
    out = technical_indicators(_bars([flat] * 34), period=2)
    assert "rsi" in out.iloc[1]["warmup"]
    assert "rsi" not in out.iloc[1]["undefined"]
    last = out.iloc[-1]
    assert not last["warmup"]
    assert set(last["undefined"]) == {"rsi", "adx", "plus_di", "minus_di"}
    for field in last["undefined"]:
        assert pd.isna(last[field])
    assert last["atr"] == last["obv"] == last["macd_hist"] == 0
    assert last["bb_lower"] == last["bb_upper"] == flat


def test_interleaved_unsigned_moves_keep_separate_indicators_and_duplicate_indices():
    up = _bars(np.arange(3, 8, dtype=np.uint8), "UP")
    down = _bars(np.arange(7, 2, -1).astype(np.uint8), "DOWN")
    mixed = pd.concat([up, down]).sample(frac=1, random_state=5)
    mixed.index = mixed.index * 7 + 2
    before = mixed.copy()
    out = technical_indicators(mixed, window=2, period=2)
    pd.testing.assert_frame_equal(mixed, before)
    assert out.index.tolist() == [2, 9, 16, 23, 30] * 2
    for label, bars in (("UP", up), ("DOWN", down)):
        group = out.loc[out.instrument_id == label].reset_index(drop=True)
        pd.testing.assert_frame_equal(group, technical_indicators(bars, window=2, period=2))
        assert group["obv"].iloc[0] == 0
        assert group["adx"].iloc[-1] == pytest.approx(100)
        assert group["rsi"].iloc[-1] == (100 if label == "UP" else 0)
    assert out.loc[out.instrument_id == "DOWN", "obv"].iloc[-1] == -down.volume.iloc[1:].sum()


def test_macd_and_directional_helpers_match_and_future_data_cannot_change_history():
    bars = _bars([100 + (i % 8) for i in range(50)])
    out = technical_indicators(bars)
    prefix = technical_indicators(bars.iloc[:39])
    pd.testing.assert_frame_equal(out.iloc[:39], prefix)
    # Independent recurrence uses the first close as the EMA seed.
    first_macd = 26 - 1
    first_signal = first_macd + 9 - 1
    fast = slow = 100
    signal = 0.0
    for i, close in enumerate(bars["close"]):
        fast += (close - fast) * 2 / 13
        slow += (close - slow) * 2 / 27
        macd = fast - slow
        signal += (macd - signal) * 2 / 10
        if i >= first_macd:
            assert out.loc[i, "macd"] == pytest.approx(macd)
        if i >= first_signal:
            assert out.loc[i, "macd_signal"] == pytest.approx(signal)
            assert out.loc[i, "macd_hist"] == pytest.approx(macd - signal)
    assert out["macd"].iloc[:first_macd].isna().all()
    assert out[["macd_signal", "macd_hist"]].iloc[:first_signal].isna().all().all()
    directional = technical.calculate_adx(bars)
    np.testing.assert_allclose(out["adx"].iloc[27:], directional["adx"].iloc[27:])
    np.testing.assert_allclose(out["plus_di"].iloc[14:], directional["+di"].iloc[14:])


def test_omitting_obv_is_explicit():
    marks = _bars([15, 12, 14]).assign(volume=np.nan, price_basis="mark")
    with pytest.raises(ValueError, match="volume"):
        technical_indicators(marks)
    out = technical_indicators(marks.drop(columns="volume"), include_obv=False)
    assert "obv" not in out and "obv" not in out.iloc[0]["warmup"]


@pytest.mark.parametrize(
    ("field", "value", "reason"),
    [
        ("interval", "1m", "interval"),
        ("price_basis", "index", "price basis"),
        ("high", 1, "high"),
        ("low", 0, "low"),
        ("volume", -1, "volume"),
        ("is_final", False, "final"),
    ],
)
def test_invalid_inputs_raise(field, value, reason):
    bars = _bars([10, 11, 12])
    bars.loc[1, field] = value
    with pytest.raises(ValueError, match=reason):
        technical_indicators(bars)


def test_invalid_windows_and_overwrites_raise():
    bars = _bars([10, 11, 12])
    with pytest.raises(ValueError, match="window"):
        technical_indicators(bars, window=1)
    with pytest.raises(ValueError, match="period"):
        technical_indicators(bars, period=True)
    with pytest.raises(ValueError, match="rsi"):
        technical_indicators(bars.assign(rsi=4))


def test_price_structure_only_uses_prior_extremes_closes_and_volume():
    bars = _bars([10, 12, 15, 9], volumes=[20, 40, 90, 10])
    bars["low"] = [8, 10, 11, 1]
    bars["high"] = [12, 14, 18, 40]
    rows = price_structure(bars, windows=[3, 2])
    assert rows["window"].tolist() == [2, 3] * len(bars)
    ready = rows.loc[rows.status == "ready"]
    assert ready["window"].tolist() == [2, 2, 3]
    early = rows.loc[rows.status == "warmup"]
    assert early[["breakout", "breakdown", "support", "prior_trend"]].isna().all().all()
    first, short, long = ready.itertuples()
    assert first.support == min(bars.low[:2])
    assert first.resistance == max(bars.high[:2])
    assert first.vs_support == pytest.approx(15 / 8 - 1)
    assert first.vs_resistance == pytest.approx(15 / 14 - 1)
    assert first.breakout and not first.breakdown
    assert first.prior_trend == pytest.approx(12 / 10 - 1)
    assert first.relative_volume == pytest.approx(90 / 30)
    # The last close is below the two-bar floor but inside the three-bar range.
    assert short.breakdown and not long.breakdown
    assert short.vs_support == pytest.approx(9 / 10 - 1)
    assert long.vs_support == pytest.approx(9 / 8 - 1)
    assert long.prior_trend == pytest.approx(15 / 10 - 1)
    assert long.relative_volume == pytest.approx(10 / 50)
    pd.testing.assert_frame_equal(rows.iloc[:-2], price_structure(bars.iloc[:-1], windows=(2, 3)))


def test_touches_are_not_breaks_and_missing_volume_is_not_zero():
    bars = _bars([10] * 8, volumes=[0, 0, 2, 0, None, 4, 4, 4])
    rows = price_structure(bars, windows=(2,))
    assert rows["volume_reason"].fillna("ok").tolist() == [
        "warmup",
        "warmup",
        "zero_baseline",
        "ok",
        "missing_current",
        "missing_history",
        "missing_history",
        "ok",
    ]
    assert rows.relative_volume.dropna().tolist() == [0, 1]
    ready = rows.iloc[2:]
    assert (ready[["vs_support", "vs_resistance", "prior_trend"]] == 0).all().all()
    assert not ready[["breakout", "breakdown"]].any().any()
    marks = bars.assign(price_basis="mark", volume_unit=None).drop(columns="volume")
    no_volume = price_structure(marks, windows=(2,))
    assert no_volume.relative_volume.isna().all()
    assert no_volume.volume_reason.iloc[2:].eq("missing_current").all()
    pd.testing.assert_series_equal(rows.support, no_volume.support)


def test_price_structure_isolates_native_intervals_and_duplicate_row_labels():
    stock = _bars([10, 9, 8]).assign(
        currency="USD", volume_unit="shares", price_basis="split_adjusted"
    )
    starts = pd.date_range("2024-01-01", periods=4, freq="h", tz="UTC")
    spot = _bars([20, 22, 24, 26], "BTC").assign(
        bar_start=starts,
        bar_end=starts + pd.Timedelta(hours=1),
        interval="1h",
        currency="USDT",
        volume_unit="BTC",
    )
    mixed = pd.concat([stock, spot]).sample(frac=1, random_state=1)
    mixed.index.name = "bar_start"
    before = mixed.copy()
    batch = price_structure(mixed, windows=(2,))
    pd.testing.assert_frame_equal(mixed, before)
    for frame in (stock, spot):
        rows = batch[batch.instrument_id == frame.instrument_id.iloc[0]]
        pd.testing.assert_frame_equal(
            rows.reset_index(drop=True), price_structure(frame, windows=[2])
        )
    assert batch.loc[batch.instrument_id == "A", "prior_trend"].iloc[-1] == pytest.approx(-0.1)
    assert batch.iloc[-1].prior_trend == pytest.approx(24 / 22 - 1)


@pytest.mark.parametrize("windows", [(), (1,), 5, (True, 2), (2.5,), (2, 2)])
def test_price_structure_rejects_invalid_windows(windows):
    with pytest.raises(ValueError, match="windows"):
        price_structure(_bars([10, 9, 8]), windows=windows)


def test_price_structure_rejects_invalid_prices_and_incompatible_volume_units():
    bars = _bars([10, 9, 8])
    with pytest.raises(ValueError, match="volume_unit"):
        price_structure(bars.assign(volume_unit=["BTC", "BTC", "ETH"]))
    with pytest.raises(ValueError, match="volume"):
        price_structure(bars.assign(volume=[-1, 1, 2]))
    with pytest.raises(ValueError, match="high"):
        price_structure(bars.assign(high=1))
    with pytest.raises(ValueError, match="interval"):
        price_structure(bars.assign(interval=["1d", "1d", "1h"]))
    with pytest.raises(ValueError, match="final"):
        price_structure(bars.assign(is_final=False))
