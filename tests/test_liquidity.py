import pandas as pd
import pytest

from omnifinan import data
from omnifinan.data.providers import fred
from omnifinan.research.liquidity import liquidity_comparison, us_liquidity
from omnifinan.research.us_macro import us_transmission

_DAYS = ["2024-06-12", "2024-06-19", "2024-06-26", "2024-07-03"]
_WALCL = "FRED:WALCL"
_TGA = "FRED:WDTGAL"
_RRP = "FRED:RRPONTSYD"


def _history():
    rows = []
    for i, day in enumerate(_DAYS):
        for series, value in ((_WALCL, 7000000 + i * 20000), (_TGA, 500000), (_RRP, 200)):
            rows.append(
                dict(
                    source="fred",
                    series_id=series,
                    observation_date=day,
                    frequency="Daily" if series == _RRP else "Weekly, As of Wednesday",
                    unit="Billions of US Dollars" if series == _RRP else "Millions of U.S. Dollars",
                    seasonal_adjustment="Not Seasonally Adjusted",
                    value=value,
                    vintage_date=day
                    if series == _RRP
                    else (pd.Timestamp(day) + pd.Timedelta(days=1)).date().isoformat(),
                    vintage_end="2024-08-01",
                )
            )
    return pd.DataFrame(rows)


def _bars():
    rows = []
    for i, day in enumerate(_DAYS):
        for instrument, currency, start, end in (
            ("US:ETF:SPY", "USD", "13:30", "20:00"),
            ("BINANCE:SPOT:BTC/USDT", "USDT", "00:00", None),
        ):
            opened = pd.Timestamp(f"{day}T{start}Z")
            rows.append(
                dict(
                    instrument_id=instrument,
                    session_date=day,
                    currency=currency,
                    interval="1d",
                    price_basis="trade" if end is None else "split_adjusted",
                    bar_start=opened,
                    bar_end=pd.Timestamp(f"{day}T{end}Z") if end else opened + pd.Timedelta(days=1),
                    close=100 + i * 10,
                    is_final=True,
                )
            )
    return pd.DataFrame(rows)


def _with_rates():
    frames = [_history()]
    for name, yields in (("DGS10", [4, 4.1, 4.2, 4]), ("DGS2", [4.5, 4.3, 4.2, 4.1])):
        frames.append(
            _history()
            .loc[lambda x: x.series_id == _RRP]
            .assign(series_id=f"FRED:{name}", unit="Percent", value=yields)
        )
    return pd.concat(frames, ignore_index=True)


def test_transmission_positive_lag_is_a_later_week_and_keeps_market_clocks():
    frame = _with_rates()
    # The previous week's 2-year yield was revised after the week of the return.
    revision = frame.iloc[[16]].assign(value=4.4, vintage_date="2024-07-04")
    frame.loc[16, "vintage_end"] = "2024-07-03"
    history = pd.concat([frame, revision], ignore_index=True)
    bars = _bars()
    out = us_transmission(history, bars, lag_weeks=1, as_of="2024-07-03")
    assert out.return_date.tolist() == _DAYS[1:] * 2
    rows = out[out.instrument_id == "US:ETF:SPY"]
    assert rows.paired.tolist() == [False, True, True]
    first = rows.iloc[1]
    assert (first.observation_date, first.return_date) == (_DAYS[1], _DAYS[2])
    assert first.macro_available_date == "2024-06-20"
    assert first.dgs10_change_bps == pytest.approx(10)
    assert first.dgs2_change_bps == pytest.approx(-20)
    assert first.spread_bps == pytest.approx(-20)
    assert first.spread_change_bps == pytest.approx(30)
    assert first.asset_return_1w == pytest.approx(120 / 110 - 1)
    assert first.change_1w_bn == pytest.approx(20)
    assert first.bar_end == pd.Timestamp("2024-06-26T20:00Z")
    assert out.loc[out.currency.eq("USDT")].iloc[1].bar_end == pd.Timestamp("2024-06-27T00:00Z")
    revised = us_transmission(history, bars, lag_weeks=1, as_of="2024-07-04").iloc[1]
    assert revised.macro_available_date == "2024-07-04"
    assert revised.spread_change_bps == pytest.approx(20)


def test_transmission_missing_yield_invalidates_both_changes_and_no_csv_vintage():
    frame = _with_rates().assign(
        source="fred_csv",
        vintage_date=None,
        vintage_end=None,
        frequency=None,
        unit=None,
        seasonal_adjustment=None,
    )
    frame.loc[13, "value"] = None
    out = us_transmission(frame, _bars())
    assert out.paired.tolist() == [False, False, False, True] * 2
    liquidity_only = liquidity_comparison(us_liquidity(frame), _bars(), lag_weeks=0)
    assert liquidity_only.paired.tolist() == [False, True, True, True] * 2
    assert out.macro_available_date.isna().all()
    assert out.dgs10_change_bps.notna().tolist() == out.paired.tolist()
    for column in ("dgs2_change_bps", "asset_return_1w", "change_1w_bn"):
        assert out[column].notna().tolist() == [False, True, True, True] * 2
    with pytest.raises(ValueError, match="fred_csv"):
        us_transmission(frame, _bars(), as_of="2024-07-01")
    with pytest.raises(ValueError, match="nonnegative integer"):
        us_transmission(frame, _bars(), lag_weeks=-1)
    bad = _with_rates()
    bad.loc[12, "unit"] = "Fraction"
    with pytest.raises(ValueError, match="unit"):
        us_transmission(bad, _bars())
    bad.loc[12, "source"] = "fred_csv"
    with pytest.raises(ValueError, match="one explicit"):
        us_transmission(bad, _bars())


def test_as_of_keeps_revision_and_change_dates_separate():
    history = _history()
    revision = history.iloc[[0]].assign(vintage_date="2024-07-15", value=6990000)
    history.loc[0, "vintage_end"] = "2024-07-14"
    records = pd.concat([history, revision], ignore_index=True).sample(frac=1, random_state=3)
    original = records.copy()
    before = us_liquidity(records, as_of="2024-07-14")
    after = us_liquidity(records, as_of="2024-07-15")
    assert before.liquidity_bn.tolist() == [6300, 6320, 6340, 6360]
    assert before.change_1w_bn.dropna().tolist() == [20, 20, 20]
    assert after.change_1w_bn.dropna().tolist() == [30, 20, 20]
    assert before.loc[1, "change_available_date"] == "2024-06-20"
    assert after.loc[1, "available_date"] == "2024-06-20"
    assert after.loc[1, "change_available_date"] == "2024-07-15"
    assert after.loc[0, "walcl_vintage_date"] == "2024-07-15"
    pd.testing.assert_frame_equal(records, original)


def test_holiday_and_skipped_week_never_reuse_nearby_daily_observations():
    history = _history()
    holiday = history.loc[(history.series_id == _RRP) & (history.observation_date == _DAYS[1])]
    tuesday = holiday.assign(observation_date="2024-06-18")
    for gap in [
        history.drop(index=holiday.index),
        history[history.observation_date != _DAYS[1]],
        history.assign(value=history.value.mask(history.index.isin(holiday.index))),
    ]:
        out = us_liquidity(pd.concat([gap, tuesday]))
        assert out.observation_date.tolist() == _DAYS
        assert out.loc[1, ["liquidity_bn", "available_date", "rrpontsyd_bn"]].isna().all()
        assert out.change_1w_bn.dropna().tolist() == [20]
        assert out.change_available_date.dropna().tolist() == ["2024-07-04"]


def test_reject_averages_and_unverified_units():
    frame = _history()
    with pytest.raises(ValueError, match="WTREGEN"):
        us_liquidity(frame.replace(_TGA, "FRED:WTREGEN"))
    with pytest.raises(ValueError, match="identifier"):
        us_liquidity(frame.assign(source_id="WTREGEN"))
    with pytest.raises(ValueError, match="unit"):
        us_liquidity(frame.assign(unit="Millions of U.S. Dollars"))
    with pytest.raises(ValueError, match="frequency"):
        us_liquidity(frame.assign(frequency="Weekly"))
    with pytest.raises(ValueError, match="seasonal_adjustment"):
        us_liquidity(frame.assign(seasonal_adjustment="Seasonally Adjusted"))


def test_no_lookahead_when_weekly_source_has_not_released_yet():
    out = us_liquidity(_history(), as_of="2024-06-19")
    assert out.observation_date.tolist() == _DAYS[:2]
    assert pd.isna(out.iloc[-1].liquidity_bn)
    assert pd.isna(out.iloc[-1].available_date)
    assert out.change_1w_bn.isna().all()


def test_public_latest_csv_requires_no_fabricated_vintage(monkeypatch):
    class Response:
        def raise_for_status(self):
            pass

    def get(url, *, params, timeout):
        code = params["id"]
        value = {"WALCL": 7000000, "WDTGAL": 500000, "RRPONTSYD": 200}[code]
        response = Response()
        response.text = f"DATE,{code}\n2024-06-12,{value}\n2024-06-19,{value}\n"
        return response

    monkeypatch.setattr(fred.requests, "get", get)
    frame = (
        data.macro([_WALCL, _TGA, _RRP], source="fred_csv", start="2024-06-01", end="2024-06-30")
        .require_complete()
        .frame
    )
    latest = us_liquidity(frame)
    assert latest.liquidity_bn.tolist() == [6300, 6300]
    assert latest.change_1w_bn.dropna().tolist() == [0]
    assert latest[["as_of", "available_date", "change_available_date"]].isna().all().all()
    with pytest.raises(ValueError, match="fred_csv"):
        us_liquidity(frame, as_of="2024-06-19")


def test_comparison_preserves_market_clocks_and_unpaired_returns():
    bars = _bars()
    spy = "US:ETF:SPY"
    btc = "BINANCE:SPOT:BTC/USDT"
    trimmed = bars.loc[~((bars.instrument_id == spy) & (bars.session_date == _DAYS[1]))]
    out = liquidity_comparison(us_liquidity(_history()), trimmed).set_index("instrument_id")
    assert out.loc[spy].paired.tolist() == [False, False, False, True]
    assert out.loc[btc].paired.tolist() == [False, True, True, True]
    assert out.loc[btc].iloc[1].asset_return_1w == pytest.approx(0.1)
    assert out.loc[btc].iloc[1].change_available_date == "2024-06-20"
    assert out.loc[spy].iloc[-1].bar_end == pd.Timestamp("2024-07-03T20:00Z")
    assert out.loc[btc].iloc[-1].bar_end == pd.Timestamp("2024-07-04T00:00Z")
    assert out.loc[btc].iloc[-1].currency == "USDT"
    assert out.loc[spy].iloc[-1].currency == "USD"
    with pytest.raises(ValueError, match="daily"):
        liquidity_comparison(us_liquidity(_history()), bars.assign(interval="1h"))


def test_liquidity_lag_uses_three_series_and_the_same_cutoff_as_transmission():
    bars = _bars()
    weekly = us_liquidity(_history(), as_of="2024-07-03")
    original = weekly.copy()
    same = liquidity_comparison(weekly, bars)
    zero = liquidity_comparison(weekly, bars, lag_weeks=0)
    assert zero.return_date.equals(zero.observation_date)
    assert zero.lag_weeks.eq(0).all()
    pd.testing.assert_frame_equal(same, zero.drop(columns=["lag_weeks", "return_date"]))
    later = liquidity_comparison(weekly, bars, lag_weeks=1)
    assert later.observation_date.tolist() == _DAYS[:-1] * 2
    assert later.return_date.tolist() == _DAYS[1:] * 2
    assert later.lag_weeks.eq(1).all()
    assert later.paired.tolist() == [False, True, True] * 2
    assert later.iloc[1].asset_return_1w == pytest.approx(120 / 110 - 1)
    full = us_transmission(_with_rates(), bars, lag_weeks=1, as_of="2024-07-03")
    pd.testing.assert_frame_equal(later, full[later.columns])
    with pytest.raises(ValueError, match="No return dates"):
        liquidity_comparison(weekly, bars, lag_weeks=4)
    pd.testing.assert_frame_equal(weekly, original)


def test_four_week_lag_crosses_year_without_extending_the_return_or_bridging_gaps():
    history = _history()
    dates = pd.to_datetime(history.observation_date) + pd.Timedelta(weeks=25)
    weekly = us_liquidity(
        history.assign(
            source="fred_csv",
            vintage_date=None,
            vintage_end=None,
            observation_date=dates.dt.strftime("%Y-%m-%d"),
        )
    )
    bars = _bars().loc[lambda x: x.currency == "USDT"].copy()
    bars["session_date"] = ["2025-01-01", "2025-01-08", "2025-01-15", "2025-01-22"]
    bars["bar_start"] = pd.to_datetime(bars.session_date, utc=True)
    bars["bar_end"] = bars.bar_start + pd.Timedelta(days=1)
    bars = bars.loc[bars.session_date != "2025-01-15"]
    out = liquidity_comparison(weekly, bars, lag_weeks=4)
    assert out.observation_date.iloc[1] == "2024-12-11"
    assert out.return_date.tolist() == ["2025-01-01", "2025-01-08", "2025-01-15", "2025-01-22"]
    assert out.paired.tolist() == [False, True, False, False]
    assert out.asset_return_1w.iloc[1] == pytest.approx(0.1)
    assert out.prior_bar_end.iloc[1] == pd.Timestamp("2025-01-02T00:00Z")
    assert out.bar_end.iloc[1] == pd.Timestamp("2025-01-09T00:00Z")
    assert out.change_available_date.isna().all()


@pytest.mark.parametrize("lag", [-1, True, 1.0, "1"])
def test_liquidity_lag_rejects_invalid_weeks(lag):
    with pytest.raises(ValueError, match="nonnegative integer"):
        liquidity_comparison(us_liquidity(_history()), _bars(), lag_weeks=lag)
