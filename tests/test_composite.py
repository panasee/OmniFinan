"""Cross-sectional eligibility, signal timing and sector demeaning."""

import numpy as np
import pandas as pd
import pytest

from omnifinan.research.composite import composite_factor
from omnifinan.research.validation import validate_factor


def _panel(days=1, members="ABCD"):
    rows = []
    for day, stamp in enumerate(pd.date_range("2024-01-01", periods=days, tz="UTC")):
        for number, member in enumerate(members, start=1):
            price = 100 + number * day
            rows.append(
                {
                    "instrument_id": member,
                    "session_date": stamp.date().isoformat(),
                    "bar_start": stamp,
                    "bar_end": stamp + pd.Timedelta(days=1),
                    "price_basis": "trade",
                    "currency": "USD",
                    "interval": "1d",
                    "is_final": True,
                    "close": price,
                    "high": price + 1,
                    "low": price - 1,
                    "volume": 100 + day,
                    "quality": float(number),
                }
            )
    return pd.DataFrame(rows)


def test_factors_share_one_daily_sample_and_signed_weights():
    bars = _panel().assign(quality=[1, 2, 3, 1000000], risk=[4, 1, 1, np.nan])
    out = composite_factor(bars, {"quality": 2, "risk": -1})
    quality = np.array([-1, 0, 1])
    risk = np.array([2, -1, -1]) / np.sqrt(3)
    np.testing.assert_allclose(out.quality_z.iloc[:3], quality)
    np.testing.assert_allclose(out.risk_z.iloc[:3], risk)
    np.testing.assert_allclose(out.composite_score.iloc[:3], (2 * quality - risk) / 3)
    assert out.composite_count.tolist() == [3] * len(bars)
    last = out.iloc[-1]
    assert last.composite_reason == "missing_factor" and last.composite_missing == ("risk",)
    assert pd.isna(last.quality_z) and pd.isna(last.composite_score)


def test_singleton_sector_removed_before_standardizing_and_group_means_are_zero():
    sectors = dict(zip("ABCDEF", ["tech", "tech", "bank", "bank", "oil", "oil"], strict=True))
    bars = _panel(members="ABCDEF").assign(quality=[1, 2, 3, 4, 1000000, np.nan])
    out = composite_factor(bars, {"quality": 1}, sectors=sectors)
    assert out.composite_count.tolist() == [4] * len(bars)
    assert out.composite_reason.iloc[4:].tolist() == ["insufficient_sector", "missing_factor"]
    assert out.composite_score.iloc[4:].isna().all()
    raw = (np.arange(1, 5) - 2.5) / np.sqrt(5 / 3)
    np.testing.assert_allclose(out.composite_raw.iloc[:4], raw)
    valid = out.dropna(subset=["composite_score"])
    groups = valid.groupby(["session_date", "composite_sector"])
    np.testing.assert_allclose(groups.composite_score.mean(), 0, atol=1e-14)
    np.testing.assert_allclose(
        valid.composite_score, valid.composite_raw - groups.composite_raw.transform("mean")
    )


def test_flat_scores_constants_and_one_member_never_receive_mechanical_ranks():
    bars = _panel()
    one = composite_factor(bars.iloc[:1], {"quality": 1})
    assert one.iloc[0].composite_reason == "insufficient_cross_section"
    constant = composite_factor(bars.assign(other=1), {"quality": 1, "other": 1})
    assert constant.composite_reason.eq("zero_variance").all()
    assert constant.composite_score.isna().all()
    cancelled = composite_factor(bars.assign(other=bars.quality), {"quality": 1, "other": -1})
    assert cancelled.composite_reason.eq("no_dispersion").all()
    assert cancelled.composite_score.isna().all()
    sector = composite_factor(
        bars.assign(quality=[1, 1, 3, 4]),
        {"quality": 1},
        sectors={"A": "a", "B": "a", "C": "b", "D": "b"},
    )
    assert sector.composite_reason.iloc[:2].eq("no_dispersion").all()
    assert sector.composite_score.notna().tolist() == [False, False, True, True]


def test_builtin_warmup_alignment_prefix_invariance_and_factor_validation():
    bars = _panel(22).assign(ret_5=0).sample(frac=1, random_state=21)
    bars.index = pd.Index(np.arange(len(bars)) % 3, name="original")
    original = bars.copy()
    weights = {"ret_5": 1, "quality": 1}
    out = composite_factor(bars, weights)
    pd.testing.assert_frame_equal(bars, original)
    pd.testing.assert_frame_equal(out[bars.columns], original)
    assert not any(name.startswith("fwd_") for name in out)
    warmup = out.session_date < "2024-01-06"
    assert out.composite_score.isna().equals(warmup)
    assert all(names == ("ret_5",) for names in out.loc[warmup, "composite_missing"])
    day = out[out.session_date == "2024-01-06"].sort_values("instrument_id")
    expected = np.array([-1.5, -0.5, 0.5, 1.5]) / np.sqrt(5 / 3)
    np.testing.assert_allclose(day.ret_5_z, expected)
    prefix = bars.session_date < "2024-01-15"
    pd.testing.assert_frame_equal(out.loc[prefix], composite_factor(bars.loc[prefix], weights))
    study = validate_factor(
        out,
        score_col="composite_score",
        split_date="2024-01-15",
        forward_horizon=1,
    )
    assert study.targets.instrument_id.eq("D").all()
    assert study.targets.session_date.min() == pd.Timestamp("2024-01-06")


@pytest.mark.parametrize("bad", [{}, {"quality": 0}, {"quality": True}, {"quality": np.inf}])
def test_invalid_weights(bad):
    with pytest.raises(ValueError, match="weight"):
        composite_factor(_panel(), bad)


@pytest.mark.parametrize("label", ["fwd_ret_1", "Forward_Return", "next_close", "label"])
def test_no_forward_labels_as_inputs(label):
    with pytest.raises(ValueError, match="forward label"):
        composite_factor(_panel().assign(**{label: 1}), {label: 1})


def test_missing_inputs_malformed_panels_and_collisions_fail_explicitly():
    bars = _panel(2)
    with pytest.raises(ValueError, match="volume"):
        composite_factor(bars.drop(columns="volume"), {"quality": 1})
    with pytest.raises(ValueError, match="complete aligned"):
        composite_factor(bars.drop(index=0), {"quality": 1})
    with pytest.raises(ValueError, match="numeric"):
        composite_factor(bars, {"is_final": 1})
    with pytest.raises(ValueError, match="finite"):
        composite_factor(bars.assign(risk=np.inf), {"risk": 1})
    with pytest.raises(ValueError, match="Unknown factors"):
        composite_factor(bars, {"missing": 1})
    with pytest.raises(ValueError, match="sectors"):
        composite_factor(bars, {"quality": 1}, sectors={"A": "technology"})
    with pytest.raises(ValueError, match="Already present"):
        composite_factor(bars.assign(quality_z=0), {"quality": 1})
