import pandas as pd
import pytest

from omnifinan import data
from omnifinan.data import queries
from omnifinan.research.alignment import macro_at_open


def _observations():
    return pd.DataFrame(
        [
            ("2024-01-01", "2024-03-10", "2024-03-11", 2.0),
            ("2024-01-01", "2024-03-12", "2024-03-13", 1.8),
            ("2024-01-01", "2024-03-14", "2024-03-20", 1.7),
            ("2024-02-01", "2024-03-13", "2024-03-15", 3.0),
            ("2024-02-01", "2024-03-16", "2024-03-20", None),
        ],
        columns=["observation_date", "vintage_date", "vintage_end", "value"],
    ).assign(unit="Percent", frequency="Monthly", seasonal_adjustment="Seasonally Adjusted")


def _history(monkeypatch, **kw):
    def fetch(q):
        return _observations().assign(series_id=q.subject)

    monkeypatch.setitem(queries._READERS, ("fred", "macro"), fetch)
    return data.macro(
        ["FRED:A", "FRED:B"],
        start="2024-01-01",
        end="2024-03-01",
        allow_partial=True,
        as_of="2024-03-20",
        **kw,
    )


def _bars():
    # Following the US spring DST transition, Chicago's next midnight is 05:00 UTC.
    times = pd.to_datetime(
        [
            "2024-03-11 00:00",
            "2024-03-11 05:00",
            "2024-03-12 13:30",
            "2024-03-13 13:30",
            "2024-03-15 13:30",
            "2024-03-18 13:30",
            "2024-03-22 13:30",
        ],
        utc=True,
    )
    return pd.DataFrame(
        dict(
            instrument_id=["BTC", "BTC", "SPY", "SPY", "SPY", "SPY", "SPY"],
            bar_start=times,
            bar_end=times + pd.Timedelta(hours=1),
            is_final=True,
            price_basis="trade",
            close=100,
        )
    )


@pytest.mark.parametrize("unit", ["us", "ns"])
def test_macro_known_at_open_uses_vintages_without_future_revisions(monkeypatch, unit):
    history = _history(monkeypatch, versions="all")
    original = history.frame.copy()
    bars = _bars()
    bars["bar_start"] = bars.bar_start.dt.as_unit(unit)
    out = macro_at_open(bars, history)
    assert len(out) == 14
    rows = out[out.series_id == "FRED:A"].reset_index(drop=True)
    assert rows.macro_cutoff.iloc[:2].tolist() == ["2024-03-09", "2024-03-10"]
    assert rows.status.tolist() == [
        "no_visible_observation",
        "visible",
        "visible",
        "visible",
        "visible",
        "missing_value",
        "outside_vintage",
    ]
    assert rows.value.iloc[1:5].tolist() == [2.0, 2.0, 1.8, 3.0]
    assert rows.value.iloc[-2:].isna().all()
    assert rows.iloc[4].vintage_date == "2024-03-13"
    assert "vintage_end" not in out
    pd.testing.assert_frame_equal(history.frame, original)


def test_rejects_current_only_and_overlaps(monkeypatch):
    with pytest.raises(ValueError, match="versions"):
        macro_at_open(_bars(), _history(monkeypatch))
    history = _history(monkeypatch, versions="all")
    history.frame.loc[0, "vintage_end"] = "2024-03-12"
    with pytest.raises(ValueError, match="Overlapping"):
        macro_at_open(_bars(), history)
