import numpy as np
import pandas as pd
import pytest

from omnifinan.research.market import (
    breadth,
    event_returns,
    event_study,
    relative_strength,
    returns,
)


def _bars():
    dates = pd.date_range("2024-04-01 13:30", periods=21, freq="B", tz="UTC")
    return pd.DataFrame(
        [
            {
                "instrument_id": symbol,
                "bar_start": date,
                "bar_end": date + pd.Timedelta(hours=6, minutes=30),
                "open": 100 + i * rate,
                "close": 100 + i * rate,
                "is_final": True,
                "price_basis": "split_adjusted",
            }
            for symbol, rate in [("A", 1), ("B", -1), ("SPY", 0)]
            for i, date in enumerate(dates)
        ]
    )


@pytest.mark.parametrize(
    "field,value", [("source", "other"), ("currency", "EUR"), ("interval", "1h"), ("source", None)]
)
def test_returns_rejects_mixed_or_missing_series_metadata(field, value):
    bars = _bars().assign(source="yahoo", currency="USD", interval="1d")
    bars.loc[0, field] = value
    with pytest.raises(ValueError, match=field):
        returns(bars)


def test_returns_rejects_ambiguous_bar_schema_and_boolean_close():
    bars = _bars()
    with pytest.raises(ValueError, match="unique"):
        returns(pd.concat([bars, bars[["close"]]], axis=1))
    with pytest.raises(ValueError, match="price_basis"):
        returns(bars.drop(columns="price_basis"))
    with pytest.raises(ValueError, match="boolean"):
        returns(bars.assign(close=True))


def test_aligned_20_bar_comparison_includes_flat_symbols_and_preserves_input():
    bars = _bars().sample(frac=1, random_state=7)
    original = bars.copy()
    changes = returns(bars)
    assert len(changes) == 63
    assert changes["ret_20"].isna().sum() == 60
    ranked = relative_strength(bars, "SPY")
    assert ranked["instrument_id"].tolist() == ["A", "B"]
    assert ranked["rank"].tolist() == [1, 2]
    assert ranked["excess_return"].tolist() == pytest.approx([0.2, -0.2])
    row = breadth(bars).iloc[0]
    assert row["advances"] == row["declines"] == row["unchanged"] == 1
    assert row["universe_size"] == 3
    assert row["advance_fraction"] == pytest.approx(1 / 3)
    pd.testing.assert_frame_equal(bars, original)


def test_reject_misaligned_or_unverified_comparisons():
    bars = _bars()
    with pytest.raises(ValueError, match="aligned"):
        breadth(bars.drop(index=3), periods=1)
    with pytest.raises(ValueError, match="21"):
        relative_strength(bars.drop(index=3), "SPY")
    with pytest.raises(ValueError, match="benchmark"):
        relative_strength(bars, "missing")
    with pytest.raises(ValueError, match="price basis"):
        breadth(bars.assign(price_basis=bars["instrument_id"]))
    with pytest.raises(ValueError, match="final"):
        returns(bars.assign(is_final=False))
    with pytest.raises(ValueError, match="Duplicate"):
        returns(pd.concat([bars, bars.iloc[:1]]))
    with pytest.raises(ValueError, match="periods"):
        returns(bars, periods=0)


def test_unsigned_lookbacks_preserve_endpoints_and_required_history():
    bars = _bars()
    stamp = "2024-04-02T08:30:00-04:00"
    pd.testing.assert_frame_equal(
        event_returns(bars, stamp, np.uint64(2)), event_returns(bars, stamp, 2)
    )
    with pytest.raises(ValueError, match="at least 256"):
        returns(bars, np.uint8(255))


def test_event_returns_wait_for_next_open_per_market():
    stocks = _bars().iloc[:3]
    start = pd.date_range("2024-04-01", periods=3, tz="UTC")
    crypto = stocks.assign(
        instrument_id="BTC",
        price_basis="trade",
        bar_start=start,
        bar_end=start + pd.Timedelta(days=1),
    )
    bars = pd.concat([stocks, crypto])
    out = event_returns(bars, "2024-04-02T08:30:00-04:00").set_index("instrument_id")
    assert out.at["A", "entry_at"] == pd.Timestamp("2024-04-02 13:30Z")
    assert out.at["BTC", "entry_at"] == pd.Timestamp("2024-04-03 00:00Z")
    after = event_returns(stocks, "2024-04-02T13:30:00Z", periods=2).iloc[0]
    assert after["forward_return"] == pytest.approx(102 / 101 - 1)
    assert after["exit_at"] == pd.Timestamp("2024-04-03 20:00Z")
    with pytest.raises(ValueError, match="timezone"):
        event_returns(stocks, "2024-04-02")
    with pytest.raises(ValueError, match="post-event"):
        event_returns(stocks, "2024-04-02T13:30:01Z", periods=2)
    with pytest.raises(ValueError, match="pre-event"):
        event_returns(stocks, "2024-01-01T00:00:00Z")


def test_batch_events_preserve_source_clocks_overlaps_and_boundary_gaps():
    bars = _bars().assign(currency="USD", interval="1d")
    events = pd.DataFrame(
        {
            "source_id": ["before", "one", "two", "third", "after"],
            "instrument_id": "FED:MONETARY",
            "source": "fed",
            "published_at": [
                "2024-03-28T15:00Z",
                "2024-04-01T17:00Z",
                "2024-04-02T13:30Z",
                "2024-04-04T13:30Z",
                "2024-04-29T14:00Z",
            ],
        }
    )
    rows = event_study(bars, events, time_col="published_at", periods=2, benchmark="SPY")
    assert len(rows) == 10 and set(rows.instrument_id) == {"A", "B"}
    assert rows.event_subject.eq("FED:MONETARY").all()
    a = rows.loc[rows.instrument_id == "A"].set_index("source_id")
    assert a.loc["before", "status"] == "missing_pre_event"
    assert a.loc["after", "status"] == "missing_post_event"
    assert a.loc[["before", "after"], ["entry_at", "overlaps", "excess_return"]].isna().all().all()
    assert a.loc["one", "entry_at"] == pd.Timestamp("2024-04-02T13:30Z")
    assert a.loc["one", "excess_return"] == pytest.approx(102 / 101 - 1)
    assert a.loc[["one", "two", "third"], "overlaps"].tolist() == [True, True, False]
    assert a.loc["two", "benchmark_return"] == 0
    with pytest.raises(ValueError, match="sessions"):
        event_study(bars.drop(index=3), events, time_col="published_at", benchmark="SPY")
    with pytest.raises(ValueError, match="distinct"):
        event_study(bars, events.assign(source_id="same"), time_col="published_at")
    with pytest.raises(ValueError, match="timezone"):
        event_study(bars, events.assign(published_at="2024-04-02"), time_col="published_at")


def test_filing_event_uses_acceptance_instead_of_filing_date():
    events = pd.DataFrame(
        [
            {
                "source_id": "accession",
                "form": "8-K",
                "filed_date": "2024-04-01",
                "accepted_at": "2024-04-01T20:30:00Z",
            }
        ]
    )
    out = event_study(_bars(), events, time_col="accepted_at")
    assert out.entry_at.eq(pd.Timestamp("2024-04-02T13:30Z")).all()
    with pytest.raises(ValueError, match="offset"):
        event_study(_bars(), events, time_col="filed_date")
