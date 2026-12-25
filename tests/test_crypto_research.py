import numpy as np
import pandas as pd
import pytest

from omnifinan import data
from omnifinan.data.providers import binance
from omnifinan.research.crypto import (
    funding_history,
    open_interest_changes,
    perp_basis,
    perp_crowding,
)

START = pd.Timestamp("2024-05-02T00:00:00Z")
SPOT = "BINANCE:SPOT:BTC/USDT"
PERP = "BINANCE:PERP:BTC/USDT:USDT"


def _perp(asset="BTC"):
    return {
        "instrument_id": PERP.replace("BTC", asset),
        "source_id": asset + "USDT",
        "source": "binance",
    }


def _bars(asset="BTC"):
    start = pd.date_range(START, periods=4, freq="h")
    perp = pd.DataFrame(
        dict(
            **_perp(asset),
            currency="USDT",
            interval="1h",
            bar_start=start,
            bar_end=start + pd.Timedelta(hours=1),
            is_final=True,
            price_basis="trade",
            close=[99, 101, 100, 102] if asset == "BTC" else [100, 100, 100, 98],
        )
    )
    spot = perp.assign(instrument_id=SPOT.replace("BTC", asset), close=100)
    return pd.concat([perp, spot], ignore_index=True)


def _funding():
    return pd.DataFrame(
        dict(
            **_perp(),
            settled_at=START + pd.to_timedelta([0, 28800000, 57600002, 72000000], unit="ms"),
            rate_decimal=[0.0001, 0, -0.0001, 0],
            mark_price=[None, 56000, 56000, 56000],
            settlement_currency="USDT",
        )
    )


def test_percentile_uses_full_window_for_unsigned_count():
    n = np.uint8(255)
    rows = int(n) + 1
    funding = pd.DataFrame(
        dict(
            **_perp(),
            settled_at=pd.date_range(START, periods=rows, freq="8h"),
            rate_decimal=np.arange(rows) / 1_000_000,
            mark_price=56000,
            settlement_currency="USDT",
        )
    )
    rates = funding_history(funding, window=n)
    assert rates.rate_percentile.iloc[:-1].isna().all()
    assert rates.rate_percentile.iloc[-1] == 1.0


def _interest(asset="BTC"):
    return pd.DataFrame(
        dict(
            **_perp(asset),
            interval="1h",
            observed_at=pd.date_range(START, periods=4, freq="h", tz="UTC"),
            unit=asset,
            currency="USDT",
            quantity=[10, 10, 10, 20],
            notional=[200, 220, 240, 210],
        )
    )


def test_basis_uses_contemporaneous_trades_and_trailing_history_by_asset():
    bars = pd.concat([_bars(), _bars("ETH")]).sample(frac=1, random_state=1)
    original = bars.copy()
    out = perp_basis(bars, window=2)
    btc = out[out.instrument_id == PERP]
    eth = out[out.instrument_id != PERP]
    assert btc.basis_bps.tolist() == pytest.approx([-100, 100, 0, 200])
    assert btc.basis_percentile.dropna().tolist() == [0.5, 1.0]
    assert eth.basis_percentile.dropna().tolist() == [0.5, 0.0]
    assert btc.bar_end.tolist() == pd.date_range(START, periods=5, freq="h")[1:].tolist()
    prefix = perp_basis(bars.loc[bars.bar_end < bars.bar_end.max()], window=2)
    pd.testing.assert_frame_equal(
        prefix, out[out.bar_end < out.bar_end.max()].reset_index(drop=True)
    )
    pd.testing.assert_frame_equal(bars, original)


def test_basis_rejects_gaps_wrong_market_and_incomplete_bars():
    bars = _bars()
    for invalid in [
        bars.drop(index=0),
        bars.drop(index=[1, 5]),
        bars.assign(interval="5m"),
        bars.assign(bar_end=bars.bar_end + pd.Timedelta(minutes=1)),
        bars.assign(price_basis="mark"),
        bars.assign(currency="USD"),
        bars.assign(source="yahoo"),
        bars.assign(source_id="ETHUSDT"),
        bars.assign(instrument_id="BINANCE:PERP:BTC/USDT:USDC"),
        bars.assign(is_final=False),
        bars.assign(fetched_at=bars.bar_start),
        bars.assign(bar_start=bars.bar_start.dt.tz_localize(None)),
        pd.concat([bars, bars]),
    ]:
        with pytest.raises(ValueError):
            perp_basis(invalid)


def test_funding_uses_actual_settlement_time_and_keeps_zero_and_missing_mark():
    funding = _funding()
    out = funding_history(funding.iloc[::-1], window=2, max_gap="9h")
    assert out.rate_bps.tolist() == [1.0, 0, -1.0, 0]
    assert pd.isna(out.mark_price.iloc[0])
    assert out.settled_at.tolist() == funding.settled_at.tolist()
    assert out.rate_percentile.dropna().tolist() == [0.0, 0.75]
    assert out.elapsed_hours.iloc[1:].tolist() == pytest.approx(
        [8, 8 + 2 / 3600000, 4 - 2 / 3600000]
    )
    gap = funding.drop(index=1)
    assert funding_history(gap).settled_at.tolist() == gap.settled_at.tolist()
    with pytest.raises(ValueError, match="max_gap"):
        funding_history(gap, max_gap="9h")
    with pytest.raises(ValueError, match="finite"):
        funding_history(funding.assign(rate_decimal=float("nan")))
    with pytest.raises(ValueError, match="settlement"):
        funding_history(funding.assign(settlement_currency="USDC"))
    with pytest.raises(ValueError, match="fetched_at"):
        funding_history(funding.assign(fetched_at=START))


@pytest.mark.parametrize("bad", [True, [False, 0.0, 1.0, 2.0], pd.date_range(START, periods=4)])
def test_numeric_observations_do_not_convert_flags_or_timestamps_to_amounts(bad):
    with pytest.raises(ValueError, match="rate"):
        funding_history(_funding().assign(rate_decimal=bad))
    with pytest.raises(ValueError, match="quantity"):
        open_interest_changes(_interest().assign(quantity=bad))


def test_open_interest_separates_quantities_from_notionals_and_handles_zero():
    btc = _interest()
    eth = _interest("ETH").assign(quantity=[1, 0, 2, 4])
    out = open_interest_changes(pd.concat([eth, btc]), window=2)
    changes = out[out.instrument_id == PERP]
    assert changes.quantity_change.dropna().tolist() == [0, 0, 1]
    assert changes.notional_change.dropna().tolist() == pytest.approx([0.1, 1 / 11, -0.125])
    assert changes.quantity_percentile.dropna().tolist() == [0.5, 1]
    assert changes.notional_percentile.dropna().tolist() == [1, 0]
    assert out[out.unit == "ETH"].quantity_change.dropna().tolist() == [-1, 1]


def test_open_interest_requires_contiguous_grid_contract_units_and_valid_values():
    frame = _interest()
    for invalid in [
        frame.drop(index=2),
        frame.assign(observed_at=frame.observed_at.dt.tz_localize(None)),
        frame.assign(observed_at=frame.observed_at + pd.Timedelta(minutes=5)),
        frame.assign(quantity=-1),
        frame.assign(notional=False),
        frame.assign(notional=float("inf")),
        frame.assign(instrument_id=SPOT),
        frame.assign(unit="ETH"),
        frame.assign(currency="USD"),
        pd.concat([frame, frame]),
    ]:
        with pytest.raises(ValueError):
            open_interest_changes(invalid)
    with pytest.raises(ValueError, match="window"):
        open_interest_changes(frame, window=True)


def test_accepts_public_provider_wire_shapes(monkeypatch):
    start = pd.Timestamp.now(tz="UTC").floor("D") - pd.Timedelta(days=2)
    end = start + pd.Timedelta(days=1)
    ms = int(start.timestamp()) * 1000

    class Reply:
        def raise_for_status(self):
            pass

    def get(url, *, params, timeout):
        response = Reply()
        if url.endswith("fundingRate"):
            payload = [dict(symbol="BTCUSDT", fundingTime=ms, fundingRate="-0.00001")]
        elif url.endswith("openInterestHist"):
            payload = [
                dict(
                    symbol="BTCUSDT",
                    timestamp=ms,
                    sumOpenInterest="5",
                    sumOpenInterestValue="250000",
                )
            ]
        else:
            close = "59036.7" if "fapi" in url else "59060.61"
            payload = [
                [
                    ms,
                    "58364",
                    "59625",
                    "56911",
                    close,
                    "5",
                    ms + 86400000 - 1,
                    "290000",
                    4,
                    "0",
                    "0",
                    "0",
                ]
            ]
        response.json = lambda: payload
        return response

    monkeypatch.setattr(binance.requests, "get", get)
    bars = data.bars([SPOT, PERP], source="binance", start=start, end=end)
    funding = data.funding(PERP, start=start, end=end)
    oi = data.open_interest(PERP, start=start, end=end, interval="1d")
    assert perp_basis(bars.frame).basis_decimal.tolist() == pytest.approx([59036.7 / 59060.61 - 1])
    assert funding_history(funding.frame).rate_bps.tolist() == [-0.1]
    assert open_interest_changes(oi.frame).quantity.tolist() == [5]
    summary = perp_crowding(bars.frame, funding.frame, oi.frame)
    assert summary.perp_quote_share.tolist() == [0.5]
    assert summary.oi_reason.tolist() == ["stale"]
    assert summary.status.tolist() == ["incomplete"]


def _trades(asset="BTC"):
    return _bars(asset).assign(
        volume_unit=asset,
        volume=[4] * 4 + [2] * 4,
        quote_volume=[390] * 4 + [210] * 4,
    )


def _settlements():
    return (
        _funding()
        .iloc[:3]
        .assign(
            settled_at=START + pd.to_timedelta([0, 7200001, 14400000], unit="ms"),
        )
    )


def _hourly_interest():
    return _interest().assign(
        observed_at=pd.date_range(START + pd.Timedelta(hours=1), periods=4, freq="h")
    )


def test_crowding_preserves_event_time_and_ranks_only_independent_observations():
    bars = _trades().sample(frac=1, random_state=5)
    # A settlement 1 ms after a close must not be rounded onto that close.
    for field in ("bar_start", "bar_end"):
        bars[field] = bars[field].dt.as_unit("s")
    rates = _settlements()
    oi = _hourly_interest()
    original = [frame.copy() for frame in (bars, rates, oi)]
    out = perp_crowding(bars, rates, oi, window=2, funding_window=1)
    assert out.rate_bps.tolist() == [1, 1, 0, -1]
    assert out.rate_percentile.dropna().tolist() == [0, 0]
    assert out.funding_age_hours.tolist() == pytest.approx([1, 2, 1 - 1 / 3600000, 0])
    assert out.status.tolist() == ["warmup", "warmup", "complete", "complete"]
    assert "quantity_change" in out.warmup.iloc[0] and "rate_percentile" in out.warmup.iloc[1]
    assert out.perp_quote_share.tolist() == [390 / 600] * len(out)
    assert out.oi_to_perp_volume.tolist() == [2.5, 2.5, 2.5, 5.0]
    assert out.quantity_change.iloc[-1] == 1
    assert out.notional_change.iloc[-1] == pytest.approx(-0.125)
    assert out.quantity_percentile.dropna().tolist() == [0.5, 1.0]
    assert out.notional_percentile.dropna().tolist() == [1.0, 0.0]
    assert out.basis_percentile.dropna().tolist() == [0.5, 1.0]
    cutoff = out.bar_end.iloc[1]
    prefix = perp_crowding(
        bars[bars.bar_end <= cutoff],
        rates[rates.settled_at <= cutoff],
        oi[oi.observed_at <= cutoff],
        window=2,
        funding_window=1,
    )
    pd.testing.assert_frame_equal(prefix, out.iloc[:2])
    for supplied, saved in zip((bars, rates, oi), original, strict=True):
        pd.testing.assert_frame_equal(supplied, saved)


def test_crowding_respects_contracts_independent_cadences_and_expiry():
    bars = pd.concat([_trades("ETH"), _trades()]).sample(frac=1, random_state=1)
    funding = _funding().iloc[:1]
    oi = pd.concat([_interest().iloc[::2], _interest("ETH").iloc[2:3].assign(quantity=7)])
    oi["interval"] = "2h"
    out = perp_crowding(bars, funding, oi, window=1, funding_window=1, max_funding_age="2h")
    btc, eth = out[out.instrument_id == PERP], out[out.instrument_id != PERP]
    assert btc.interval.eq("1h").all() and btc.oi_interval.eq("2h").all()
    assert btc.funding_reason.tolist() == ["", "", "stale", "stale"]
    assert btc.rate_bps.iloc[2:].isna().all()
    assert btc.settled_at.eq(START).all()
    assert btc.oi_age_hours.tolist() == [1, 0, 1, 2]
    assert btc.oi_reason.tolist() == ["", "", "", "stale"]
    assert (
        btc.iloc[-1][["quantity", "notional", "oi_to_perp_volume", "quantity_percentile"]]
        .isna()
        .all()
    )
    assert eth.funding_reason.eq("missing").all() and eth.settled_at.isna().all()
    assert eth.oi_reason.tolist() == ["missing", "", "", "stale"]
    assert eth.quantity.dropna().tolist() == [7, 7]
    assert eth.status.eq("incomplete").all()


def test_crowding_zero_denominators_and_invalid_operands():
    bars = _trades()
    oi = _hourly_interest().assign(quantity=[10, 0, 20, 30], notional=[100, 0, 200, 300])
    rates = _settlements()
    bars.loc[bars.bar_end == bars.bar_end.max(), ["volume", "quote_volume"]] = 0
    out = perp_crowding(bars, rates, oi, window=1, funding_window=1)
    assert out.status.iloc[2:].tolist() == ["undefined", "undefined"]
    assert set(out.undefined.iloc[2]) == {"quantity_change", "notional_change"}
    assert set(out.undefined.iloc[3]) == {"perp_quote_share", "oi_to_perp_volume"}
    assert pd.isna(out.perp_quote_share.iloc[-1]) and pd.isna(out.oi_to_perp_volume.iloc[-1])
    for invalid in [
        bars.assign(volume_unit="ETH"),
        bars.assign(volume=-1),
        bars.assign(volume=[True] + [1.0] * 7),
        bars.assign(quote_volume=float("inf")),
    ]:
        with pytest.raises(ValueError, match="volume"):
            perp_crowding(invalid, rates, oi)
    with pytest.raises(ValueError, match="max_funding_age"):
        perp_crowding(bars, rates, oi, max_funding_age="0h")
    with pytest.raises(TypeError, match="max_funding_age"):
        perp_crowding(bars, rates, oi, max_funding_age=9)
    with pytest.raises(ValueError, match="Gap"):
        perp_crowding(bars, rates, oi.drop(index=2))
