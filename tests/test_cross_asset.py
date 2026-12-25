"""Exact close-to-close timing, calendar gaps and signed lag conventions."""

import json
from statistics import correlation

import numpy as np
import pandas as pd
import pytest

from omnifinan import catalog
from omnifinan.research.cross_asset import lead_lag

BTC = "BINANCE:SPOT:BTC/USDT"
ETH = "BINANCE:SPOT:ETH/USDT"
SPY = "US:ETF:SPY"
X = np.array([0.05, -0.1, 0.4, 0.1, -0.25, 0.2])
Y = np.r_[0.7, X[:-1]]
HOURS = pd.date_range("2024-11-25", periods=len(X) + 1, freq="h", tz="UTC")
SESSIONS = pd.to_datetime(
    [
        "2024-11-25 21:00",
        "2024-11-26 21:00",
        "2024-11-27 21:00",
        "2024-11-29 18:00",
        "2024-12-02 21:00",
        "2024-12-03 21:00",
        "2024-12-04 21:00",
    ],
    utc=True,
)


def _prices(returns):
    return 100 * np.cumprod(np.r_[1, returns + 1])


def _crypto(symbol=BTC, closes=HOURS, prices=None):
    return pd.DataFrame(
        dict(
            instrument_id=symbol,
            source="binance",
            price_basis="trade",
            currency="USDT",
            interval="1h",
            is_final=True,
            bar_start=closes - pd.Timedelta(hours=1),
            bar_end=closes,
            close=_prices(X) if prices is None else prices,
        )
    )


def _us(symbol=SPY, closes=SESSIONS, prices=None):
    starts = closes.tz_convert("America/New_York").normalize() + pd.Timedelta(hours=9, minutes=30)
    return pd.DataFrame(
        dict(
            instrument_id=symbol,
            source="yahoo",
            price_basis="dividend_adjusted",
            currency="USD",
            interval="1d",
            is_final=True,
            bar_start=starts.tz_convert("UTC"),
            bar_end=closes,
            close=_prices(X) if prices is None else prices,
        )
    )


def test_signed_lags_and_actual_return_boundaries():
    bars = pd.concat([_crypto(), _crypto(ETH, prices=_prices(Y))]).sample(frac=1, random_state=2)
    original = bars.copy()
    out = lead_lag(bars, reference=BTC)
    assert out.lag.tolist() == [-1, 0, 1]
    assert out.n_pairs.tolist() == [5, 6, 5]
    assert out.lag_unit.eq("1h").all() and out.status.eq("complete").all()
    assert out.correlation.tolist() == pytest.approx(
        [
            correlation(X[1:], Y[:-1]),
            correlation(X, Y),
            1,
        ]
    )
    positive = out.iloc[-1]
    assert (positive.reference_start, positive.reference_end) == (HOURS[0], HOURS[-2])
    assert (positive.instrument_start, positive.instrument_end) == (HOURS[1], HOURS[-1])
    reverse = lead_lag(bars, reference=ETH)
    assert reverse.correlation.tolist() == pytest.approx(out.correlation.tolist()[::-1])
    pd.testing.assert_frame_equal(bars, original)


def test_gap_before_shift_does_not_collapse_lags():
    bars = pd.concat([_crypto(), _crypto(ETH, prices=_prices(Y)).drop(index=2)])
    out = lead_lag(bars, reference=BTC)
    assert out.expected_pairs.tolist() == [5, 6, 5]
    assert out.n_pairs.tolist() == [3, 4, 3]
    assert out.missing_pairs.eq(2).all() and out.instrument_missing.eq(2).all()
    assert out.reference_missing.eq(0).all() and out.status.eq("incomplete").all()
    assert out.correlation.tolist() == pytest.approx(
        [
            correlation(X[[1, 4, 5]], Y[[0, 3, 4]]),
            correlation(X[[0, 3, 4, 5]], Y[[0, 3, 4, 5]]),
            1,
        ]
    )


def test_every_pair_once_and_undefined_samples_remain_visible():
    constant = _crypto("BINANCE:PERP:BTC/USDT:USDT", prices=np.full(len(HOURS), 12.0))
    bars = pd.concat([_crypto(), _crypto(ETH, prices=_prices(Y)), constant])
    out = lead_lag(bars, lags=[0])
    assert out.status.tolist() == ["constant", "constant", "complete"]
    assert out.correlation.isna().tolist() == [True, True, False]
    selected = lead_lag(bars, reference=BTC, lags=[0])
    assert selected.instrument_id.tolist() == [constant.instrument_id.iloc[0], ETH]
    short = lead_lag(bars, reference=BTC, lags=[4, 9])
    assert short.n_pairs.tolist() == [2, 0, 2, 0]
    assert short.status.eq("insufficient").all() and short.correlation.isna().all()
    assert short.loc[short.n_pairs == 0, "reference_start"].isna().all()
    json.dumps(catalog.summarize(short), allow_nan=False)


def test_exact_us_closes_keep_early_close_and_exclude_off_hours_and_weekends():
    hours = pd.date_range(SESSIONS[0], SESSIONS[-1], freq="h")
    crypto = _crypto(closes=hours, prices=np.full(len(hours), 900.0))
    crypto.loc[crypto.bar_end.isin(SESSIONS), "close"] = _prices(X)
    bars = pd.concat([_us(), crypto])
    with pytest.raises(ValueError, match="us_close"):
        lead_lag(bars)
    out = lead_lag(bars, reference=SPY, alignment="us_close")
    assert out.lag_unit.eq("us_session").all()
    assert out.n_pairs.tolist() == [5, 6, 5]
    assert out.iloc[1].correlation == pytest.approx(1)
    assert out.reference_currency.eq("USD").all() and out.currency.eq("USDT").all()
    assert out.reference_interval.eq("1d").all() and out.interval.eq("1h").all()
    # Adjacent hourly quotes, including later quotes, cannot replace the early close.
    gap = crypto.loc[crypto.bar_end != SESSIONS[3]]
    affected = lead_lag(pd.concat([_us(), gap]), reference=SPY, alignment="us_close")
    assert affected.instrument_missing.eq(2).all()
    assert affected.n_pairs.tolist() == [3, 4, 3]
    outside = crypto.loc[~crypto.bar_end.isin(SESSIONS)]
    missing = lead_lag(pd.concat([_us(), outside]), reference=SPY, alignment="us_close")
    assert missing.n_pairs.eq(0).all() and missing.instrument_id.eq(BTC).all()
    assert missing.status.eq("insufficient").all()


def test_endpoint_and_common_missing_sessions_use_the_full_calendar():
    # Neither leg owns both boundaries. An inner join would remove the gaps.
    bars = pd.concat([_us().iloc[1:], _crypto(closes=SESSIONS).iloc[:-1]])
    row = lead_lag(bars, reference=SPY, alignment="us_close", lags=[0]).iloc[0]
    assert (row.axis_start, row.axis_end) == (SESSIONS[0], SESSIONS[-1])
    assert (row.reference_start, row.instrument_end) == (SESSIONS[1], SESSIONS[-2])
    assert (row.expected_pairs, row.n_pairs, row.missing_pairs) == (6, 4, 2)
    assert (row.reference_missing, row.instrument_missing) == (1, 1)
    us = pd.concat([_us(), _us("US:STOCK:AAPL")]).drop(index=2)
    combined = lead_lag(us, lags=[0]).iloc[0]
    assert (combined.reference_missing, combined.instrument_missing, combined.missing_pairs) == (
        2,
        2,
        2,
    )
    assert combined.status == "incomplete" and combined.correlation == pytest.approx(1)


def test_daylight_saving_shifts_the_exact_us_close():
    times = pd.to_datetime(
        ["2024-03-07 21:00", "2024-03-08 21:00", "2024-03-11 20:00", "2024-03-12 20:00"], utc=True
    )
    values = _prices(X[:3])
    bars = pd.concat([_us(closes=times, prices=values), _crypto(closes=times, prices=values)])
    pair = lead_lag(bars, reference=SPY, alignment="us_close", lags=[0]).iloc[0]
    assert pair.correlation == pytest.approx(1)
    assert pair.reference_end == pair.instrument_end == times[-1]


def test_invalid_inputs_reject_misalignment_and_ambiguous_lags():
    us, coin = _us(), _crypto()
    with pytest.raises(ValueError, match="two instruments"):
        lead_lag(us, reference=SPY)
    with pytest.raises(ValueError, match="reference"):
        lead_lag(pd.concat([_crypto(ETH), coin]), reference=SPY)
    for lags in ([0, 0], [], [False], [0.5], "1"):
        with pytest.raises(ValueError, match="lags"):
            lead_lag(us, lags=lags)
    with pytest.raises(ValueError, match="min_pairs"):
        lead_lag(us, min_pairs=1)
    for bad in [coin.assign(interval="1d"), coin.assign(price_basis="mark")]:
        with pytest.raises(ValueError, match="1h Binance trade"):
            lead_lag(pd.concat([us, bad]), alignment="us_close")
    with pytest.raises(ValueError, match="regular US sessions"):
        lead_lag(
            pd.concat([us.assign(bar_end=us.bar_end + pd.Timedelta(minutes=1)), coin]),
            alignment="us_close",
        )
    with pytest.raises(ValueError, match="UTC interval grid"):
        lead_lag(
            pd.concat([_crypto(ETH), coin.assign(bar_end=coin.bar_end - pd.Timedelta(minutes=1))])
        )
    with pytest.raises(ValueError, match="price_basis"):
        lead_lag(pd.concat([_crypto(ETH), coin.assign(price_basis="mark")]))
