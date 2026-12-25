import numpy as np
import pandas as pd
import pytest

from omnifinan.research.market import relative_strength, returns
from omnifinan.research.screening import screen_market, sector_breadth, sector_rotation

MEMBERS = {"A": "tech", "B": "tech", "C": "banks"}


def _bars():
    rows = []
    for symbol, values in {
        "SPY": [100, 105, 100, 100],
        "A": [100, 104, 120, 104],
        "B": [100, 100, 100, 100],
        "C": [100, 100, 90, 110],
    }.items():
        for day, price in enumerate(values):
            ts = pd.Timestamp("2025-01-06T14:30Z") + pd.Timedelta(days=day)
            rows.append(
                dict(
                    instrument_id=symbol,
                    bar_start=ts,
                    bar_end=ts + pd.Timedelta("6h30m"),
                    close=price,
                    is_final=True,
                    price_basis="split_adjusted",
                    interval="1d",
                    currency="USD",
                    source="yahoo",
                )
            )
    return pd.DataFrame(rows).sample(frac=1, random_state=52)


def test_rolls_fixed_constituents_and_counts_flat_returns():
    bars = _bars()
    initial = bars.copy()
    out = sector_rotation(bars, MEMBERS, "SPY", periods=2)
    assert out.sector.tolist() == ["tech", "banks", "banks", "tech"]
    assert out.member_count.tolist() == [2, 1, 1, 2]
    assert out.advance_fraction.tolist() == [0.5, 0, 1, 0]
    assert out.sector_return.tolist() == pytest.approx([0.1, -0.1, 0.1, 0])
    assert out.iloc[2].excess_return == pytest.approx(0.1 - (100 / 105 - 1))
    assert out.rank_change.iloc[:2].isna().all()
    assert out.rank_change.iloc[2:].tolist() == [1, -1]
    pd.testing.assert_frame_equal(bars, initial)


def test_sector_breadth_ranks_participation_and_strict_extremes():
    bars = _bars()
    out = sector_breadth(bars, MEMBERS, "SPY", periods=2)
    ranks = sector_rotation(bars, MEMBERS, "SPY", periods=2)
    pd.testing.assert_frame_equal(out[ranks.columns], ranks)
    assert out.median_return.tolist() == pytest.approx([0.1, -0.1, 0.1, 0])
    assert out.return_dispersion.tolist() == pytest.approx([0.1, 0, 0, 0])
    assert out.outperform_fraction.tolist() == [0.5, 0, 1, 1]
    assert out.above_mean_fraction.tolist() == [0.5, 0, 1, 0]
    assert out.new_high_count.tolist() == [1, 0, 1, 0]
    assert out.new_low_count.tolist() == [0, 1, 0, 0]

    # The final session cannot change previous breadth or ranks.
    partial = sector_breadth(bars[bars.bar_end < bars.bar_end.max()], MEMBERS, "SPY", periods=2)
    pd.testing.assert_frame_equal(out.iloc[:2], partial)
    overall = sector_breadth(bars, dict.fromkeys(MEMBERS, "all"), "SPY", periods=2)
    assert overall.member_count.tolist() == [3, 3]
    assert overall.new_high_count.tolist() == [1, 1]
    assert overall.new_low_count.tolist() == [1, 0]
    assert overall.outperform_fraction.tolist() == pytest.approx([1 / 3, 1])
    with pytest.raises(ValueError, match="fixed universe"):
        sector_breadth(bars.drop(index=6), MEMBERS, "SPY", periods=2)


def test_screen_retains_excluded_names_and_ties():
    bars = _bars()
    out = screen_market(bars, MEMBERS, "SPY", periods=2, min_return=0)
    assert out.instrument_id.tolist() == ["C", "A", "B"]
    assert out["rank"].tolist() == [1, 2, 2]
    assert out.selected.all()
    out = screen_market(
        bars.drop(index=6), {**MEMBERS, "D": "banks"}, "SPY", periods=2, min_excess=0.05
    ).set_index("instrument_id")
    assert out["selected"].to_dict() == {"C": True, "A": False, "B": False, "D": False}
    assert out["reason"].to_dict() == {
        "C": "",
        "B": "below_excess",
        "A": "incomplete_window",
        "D": "no_data",
    }
    assert out.loc["A", "bars_observed"] == 2
    assert pd.isna(out.loc["A", "ret_2"]) and pd.isna(out.loc["D", "rank"])
    assert out.loc["C", "excess_return"] == pytest.approx(0.1 - (100 / 105 - 1))
    with pytest.raises(ValueError, match="fixed universe"):
        sector_rotation(bars.drop(index=6), MEMBERS, "SPY", periods=2)


def test_exact_return_and_excess_thresholds_are_inclusive():
    bars = _bars()
    bars = bars.loc[bars.bar_end < bars.bar_end.max()].copy()
    # A goes from 100 to 120. SPY remains at 100.
    result = screen_market(bars, MEMBERS, "SPY", periods=2, min_return=0.2, min_excess=0.2)
    assert result.query("selected").instrument_id.tolist() == ["A"]
    bars.loc[(bars.instrument_id == "A") & bars.bar_end.eq(bars.bar_end.max()), "close"] = 119
    assert not screen_market(bars, MEMBERS, "SPY", periods=2, min_return=0.2).selected.any()


def test_public_returns_share_the_same_boundary_as_screen_and_sector():
    bars = _bars()
    bars = bars.loc[bars.bar_end < bars.bar_end.max()].copy()
    member = {"A": "tech"}
    threshold = 0.2
    assert returns(bars, 2).query("instrument_id == 'A'").ret_2.iloc[-1] == threshold
    assert relative_strength(bars, "SPY", 2).iloc[0].excess_return == threshold
    assert sector_rotation(bars, member, "SPY", periods=2).sector_return.item() == threshold
    assert screen_market(bars, member, "SPY", periods=2).ret_2.item() == threshold


@pytest.mark.parametrize("operation", [screen_market, sector_breadth])
def test_unsigned_lookback_matches_integer_window(operation):
    bars = _bars()
    expected = operation(bars, MEMBERS, "SPY", periods=2)
    actual = operation(bars, MEMBERS, "SPY", periods=np.uint64(2))
    pd.testing.assert_frame_equal(actual, expected)


def test_rejects_unknown_calendar_or_noncomparable_inputs():
    bars = _bars()
    with pytest.raises(ValueError, match="Benchmark"):
        screen_market(bars.drop(index=2), MEMBERS, "SPY", periods=2)
    with pytest.raises(ValueError, match="separately"):
        screen_market(bars, {**MEMBERS, "SPY": "funds"}, "SPY")
    with pytest.raises(ValueError, match="finite"):
        screen_market(bars, MEMBERS, "SPY", min_return=float("nan"))
    bars.loc[6, "currency"] = "EUR"
    with pytest.raises(ValueError, match="currency"):
        sector_rotation(bars, MEMBERS, "SPY", periods=2)
    bars.loc[6, "currency"] = "USD"
    bars.loc[6, "bar_start"] += pd.Timedelta(minutes=5)
    with pytest.raises(ValueError, match="sessions"):
        screen_market(bars, MEMBERS, "SPY", periods=2)
