import builtins

import numpy as np
import pandas as pd
import pytest

from omnifinan import research
from omnifinan.analysis import technical


def test_explicit_valuation_assumptions():
    assert research.owner_earnings(100, 20, 30, 5) == 85
    assert research.ev_ebitda_equity(100, 10, 80) == 920
    assert research.residual_income_value(100, 2, 0.1) == 120
    assert research.dcf_intrinsic_value(10, growth_rate=0, terminal_growth=0) == pytest.approx(100)
    with pytest.raises(ValueError):
        research.residual_income_value(100, 2, 0.1, 0.1)
    with pytest.raises(ValueError):
        research.owner_earnings(100, 20, -30, 5)


def test_indicators_do_not_modify_bars():
    bars = pd.DataFrame(
        dict(
            close=[1.0, 2.0, 3.0, 2.0],
            high=[2.0, 3.0, 4.0, 3.0],
            low=[0.5, 1.0, 2.0, 1.0],
            volume=[4, 5, 6, 7],
        )
    )
    original = bars.copy()
    assert technical.calculate_obv(bars).tolist() == [0, 5, 11, 4]
    assert technical.calculate_rsi(bars, 2).iloc[2:].tolist() == [100, 50]
    assert technical.calculate_atr(bars, 2).iloc[-1] == 2.0
    assert not technical.calculate_adx(bars, 2).empty
    pd.testing.assert_frame_equal(bars, original)


@pytest.mark.parametrize(
    "expression", ["Ref($close,1)", "Mean($close,5)", "Std($close,20)", "Rank($close,20)"]
)
def test_factor_windows_do_not_cross_symbols_or_reindex_rows(expression):
    frame = pd.DataFrame(
        {
            "instrument_id": ["A", "B"] * 21,
            "bar_end": pd.date_range("2024-01-01", periods=21, tz="UTC").repeat(2),
            "close": [price for i in range(21) for price in (i + 1, 200 - i)],
        },
        index=[8, 8, 4] * 14,
    )
    expected = pd.concat(
        [
            research.apply_factor(expression, group[["close"]])
            for _, group in frame.reset_index(drop=True).groupby("instrument_id")
        ]
    ).sort_index()
    expected.index = frame.index
    pd.testing.assert_series_equal(research.apply_factor(expression, frame), expected)


@pytest.mark.parametrize(
    "dates", [["2024-01-02", "2024-01-01"], ["2024-01-01", "2024-01-01"], ["2024-01-01", None]]
)
def test_factor_rejects_unordered_or_missing_closes(dates):
    frame = pd.DataFrame({"bar_end": dates, "close": [1, 2]})
    with pytest.raises(ValueError, match="bar_end"):
        research.apply_factor("Ref($close,1)", frame)


@pytest.mark.parametrize(
    ("fn", "amounts"),
    [
        (research.owner_earnings, (10, 5, 20, 0)),
        (research.ev_ebitda_equity, (100, 10, 80)),
        (research.valuation_signal, (115, 100)),
        (research.dcf_intrinsic_value, (200, 1)),
    ],
)
def test_numpy_amounts_cannot_wrap_valuation_arithmetic(fn, amounts):
    assert fn(*map(np.uint8, amounts)) == fn(*amounts)


def test_valuation_signal_rejects_invalid_comparisons():
    assert research.valuation_signal(85, 100) == "bullish"
    assert research.valuation_signal(115, 100) == "bearish"
    assert research.valuation_signal(99, 100) == "neutral"
    for field in ("current_price", "intrinsic_value", "margin_threshold"):
        for bad in (float("nan"), float("inf"), -1, 0, True):
            args = dict(current_price=80, intrinsic_value=100, margin_threshold=0.1)
            with pytest.raises(ValueError, match=field):
                research.valuation_signal(**{**args, field: bad})


def test_pdf_import_preserves_unrelated_dependency_failure(monkeypatch, tmp_path):
    original = builtins.__import__

    def load(name, *args, **kwargs):
        if name == "pypdf":
            raise ModuleNotFoundError("broken subdependency", name="transitive")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", load)
    with pytest.raises(ModuleNotFoundError, match="broken subdependency"):
        research.parse_pdf_report(tmp_path / "file.pdf")
