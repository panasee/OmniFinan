from datetime import date

import pandas as pd
import pytest

from omnifinan import data, research
from omnifinan.data.providers import fred
from omnifinan.research.macro import macro_changes, macro_snapshot, rate_spread


def _series(name, values, frequency="Monthly", unit="Index"):
    return pd.DataFrame(
        {
            "source": "fred",
            "series_id": name,
            "observation_date": list(values),
            "value": list(values.values()),
            "frequency": frequency,
            "unit": unit,
            "seasonal_adjustment": "Not Seasonally Adjusted",
            "vintage_date": "2024-05-15",
            "vintage_end": "2024-05-31",
            "available_at": None,
        }
    )


def _indexes():
    # Leave a large gap before the first YoY comparison. Four endpoints suffice.
    series = []
    for key, current in (("INDPRO", 103), ("CPIAUCSL", 104)):
        frame = _series(
            "FRED:" + key,
            {"2023-01-01": 100, "2023-04-01": 100, "2024-01-01": 104, "2024-04-01": current},
            unit="Index 2017=100" if key == "INDPRO" else "Index 1982-1984=100",
        )
        series.append(frame.assign(source_id=key, seasonal_adjustment="Seasonally Adjusted"))
    return pd.concat(series, ignore_index=True)


def test_cycle_uses_exact_calendar_months_and_latest_required_vintage():
    rows = _indexes()
    revision = rows.iloc[[0]].assign(value=102, vintage_date="2024-05-22")
    rows.loc[0, "vintage_end"] = "2024-05-21"
    history = pd.concat([rows, revision]).sample(frac=1, random_state=47)
    earlier = research.us_cycle(history, as_of="2024-05-21")
    expected = pd.date_range("2023-01-01", "2024-04-01", freq="MS")
    assert earlier.observation_date.tolist() == expected.strftime("%Y-%m-%d").tolist()
    assert earlier.iloc[:-1].status.eq("warmup").all()
    first = earlier.iloc[-1]
    assert first.status == "ready" and first.available_date == "2024-05-15"
    assert first.industrial_yoy == pytest.approx(0.03)
    assert first.industrial_change_pp == pytest.approx(-1)
    assert first.industrial_momentum == "falling" and first.cpi_momentum == "flat"
    after = research.us_cycle(history, as_of="2024-05-22").iloc[-1]
    assert after.industrial_momentum == "rising"
    assert after.industrial_change_pp == pytest.approx(100 * (1.03 - 104 / 102))
    assert after.available_date == "2024-05-22"

    gap = research.us_cycle(history, months=2).iloc[-1]
    assert gap.status == "missing_input" and pd.isna(gap.industrial_change_pp)
    assert pd.isna(gap.industrial_momentum) and pd.isna(gap.available_date)
    assert gap.industrial_yoy == pytest.approx(0.03)


def test_cycle_csv_gaps_and_definitions():
    csv = _indexes().assign(
        source="fred_csv",
        unit=None,
        frequency=None,
        seasonal_adjustment=None,
        vintage_date=None,
        vintage_end=None,
    )
    csv.loc[4, "value"] = None
    latest = research.us_cycle(csv).iloc[-1]
    assert latest.industrial_momentum == "falling" and pd.isna(latest.cpi_momentum)
    assert pd.isna(latest.as_of) and pd.isna(latest.available_date)
    with pytest.raises(ValueError, match="fred_csv"):
        research.us_cycle(csv, as_of="2024-05-20")
    with pytest.raises(ValueError, match="Missing visible"):
        research.us_cycle(csv.iloc[:4])
    with pytest.raises(ValueError, match="source identifier"):
        research.us_cycle(csv.assign(source_id="CPI"))
    with pytest.raises(ValueError, match="positive index"):
        research.us_cycle(csv.assign(value=0))
    with pytest.raises(ValueError, match="positive integer"):
        research.us_cycle(csv, months=True)
    with pytest.raises(ValueError, match="frequency"):
        research.us_cycle(_indexes().assign(frequency="Quarterly"))
    with pytest.raises(ValueError, match="unit"):
        research.us_cycle(_indexes().assign(unit="Index change"))
    changed = _indexes()
    changed.loc[0, "unit"] = "Index 2012=100"
    with pytest.raises(ValueError, match="inconsistent unit"):
        research.us_cycle(changed)


def test_snapshot_public_fred_vintages_select_inclusive_interval(monkeypatch):
    def get(endpoint, **params):
        if endpoint == "series":
            return {
                "seriess": [
                    dict(
                        id="A191RL1Q225SBEA",
                        realtime_start="1776-07-04",
                        realtime_end="9999-12-31",
                        units="Percent Change",
                        frequency="Quarterly",
                        seasonal_adjustment="SA",
                    )
                ]
            }
        versions = [
            ("2024-04-25", "2024-05-29", "1.6"),
            ("2024-05-30", "2024-06-15", "1.3"),
            ("2024-06-16", "9999-12-31", "."),
        ]
        rows = [
            dict(date="2024-01-01", realtime_start=start, realtime_end=end, value=value)
            for start, end, value in versions
        ]
        return {"offset": 0, "count": len(rows), "observations": rows}

    monkeypatch.setattr(fred, "_get", get)
    frame = data.macro(
        "FRED:A191RL1Q225SBEA",
        start="2024-01-01",
        end="2024-04-01",
        as_of="2024-06-30",
        versions="all",
        allow_partial=True,
    ).frame
    assert macro_snapshot(frame, as_of="2024-04-24").empty
    first = macro_snapshot(frame, as_of=date(2024, 5, 10)).iloc[0]
    assert (first.value, first.vintage_date, first.vintage_end) == (1.6, "2024-04-25", "2024-05-10")
    assert macro_snapshot(frame, as_of="2024-05-30").value.tolist() == [1.3]
    assert macro_snapshot(frame).value.isna().all()
    with pytest.raises(ValueError, match="date-only"):
        macro_snapshot(frame, as_of="2024-05-30T07:00:00Z")
    with pytest.raises(ValueError, match="exceeds"):
        macro_snapshot(frame, as_of="2024-07-01")


def test_snapshot_keeps_published_forecasts_but_not_future_revisions():
    forecast = _series("Forecast", {"2024-09-01": 1.0})
    revised = forecast.assign(vintage_date="2024-05-24", value=2.0)
    history = pd.concat([forecast.assign(vintage_end="2024-05-23"), revised])
    snapshot = macro_snapshot(history, as_of="2024-05-22")
    assert snapshot.observation_date.tolist() == ["2024-09-01"]
    assert snapshot.value.tolist() == [1.0]
    assert snapshot.vintage_end.tolist() == ["2024-05-22"]


def test_snapshot_rejects_ambiguous_versions_instead_of_using_last_row():
    original = _series("A", {"2024-01-01": 1.0})
    for other in [original.assign(value=2.0), original.assign(vintage_date="2024-05-16")]:
        with pytest.raises(ValueError, match="Multiple active"):
            macro_snapshot(pd.concat([original, other]))
    with pytest.raises(ValueError, match="Inverted"):
        macro_snapshot(original.assign(vintage_end="2024-05-01"))
    with pytest.raises(ValueError, match="exceeds"):
        macro_snapshot(
            pd.concat([original, original.assign(series_id="B", vintage_end="2024-05-15")])
        )
    with pytest.raises(ValueError, match="mix"):
        macro_snapshot(original.assign(vintage_date=None))


def test_changes_by_exact_month_and_quarter_not_previous_row():
    monthly = _series(
        "A",
        {
            "2023-01-31": 100,
            "2023-02-28": 90,
            "2024-01-31": 105,
            "2024-02-29": 108,
            "2024-04-30": 120,
        },
    )
    quarterly = _series(
        "B", {"2023-01-01": 50, "2023-10-01": 60, "2024-01-01": 66}, "Quarterly", "Dollars"
    )
    frame = pd.concat([monthly, quarterly]).sample(frac=1, random_state=7)
    original = frame.copy()
    data_out = macro_changes(frame).set_index(["series_id", "observation_date"])
    jan = data_out.loc[("A", "2024-01-31")]
    assert jan.yoy == pytest.approx(0.05)
    assert pd.isna(jan.mom)
    feb = data_out.loc[("A", "2024-02-29")]
    assert feb.mom == pytest.approx(3 / 105) and feb.yoy == pytest.approx(0.2)
    assert pd.isna(feb.qoq)
    assert pd.isna(data_out.loc[("A", "2024-04-30"), "mom"])
    assert pd.isna(data_out.loc[("B", "2023-10-01"), "qoq"])
    q1 = data_out.loc[("B", "2024-01-01")]
    assert q1.qoq == pytest.approx(0.1) and q1.yoy == pytest.approx(0.32)
    assert pd.isna(q1.mom) and (q1.yoy_diff, q1.qoq_diff) == (16, 6)
    pd.testing.assert_frame_equal(frame, original)


def test_later_change_to_prior_period_never_rewrites_earlier_signal():
    first = _series("A", {"2024-01-01": 100.0}).assign(vintage_end="2024-05-20")
    revision = _series("A", {"2024-01-01": 110.0}).assign(vintage_date="2024-05-21")
    current = _series("A", {"2024-02-01": 121.0})
    frame = pd.concat([current, revision, first])
    assert macro_changes(frame, as_of="2024-05-20").mom.dropna().tolist() == pytest.approx([0.21])
    assert macro_changes(frame, as_of="2024-05-21").mom.dropna().tolist() == pytest.approx([0.1])
    incomplete = pd.concat([current, revision])
    assert macro_changes(incomplete, as_of="2024-05-20").mom.isna().all()


def test_changes_missing_and_zero_bases_and_rebased_indices():
    frame = _series("A", {"2024-01-01": 0, "2024-02-01": 4, "2024-03-01": None, "2024-04-01": 8})
    changes = macro_changes(frame)
    assert changes.mom.isna().all()
    assert changes.mom_diff.dropna().tolist() == [4.0]
    with pytest.raises(ValueError, match="change in unit"):
        macro_changes(frame.assign(unit=["Index 2010", "Index 2020", "Index 2020", "Index 2020"]))
    with pytest.raises(ValueError, match="calendar period"):
        macro_changes(_series("X", {"2024-01-01": 1, "2024-01-20": 2}))


def test_spread_preserves_unmatched_dates_and_uses_only_visible_rate():
    long = _series("10Y", {"2024-05-01": 4.5, "2024-05-02": 4.7}, "Daily", "Percent")
    old = long.iloc[:1].assign(vintage_end="2024-05-20")
    new = old.assign(vintage_date="2024-05-21", vintage_end="2024-05-31", value=4.6)
    short = _series("2Y", {"2024-05-01": 460, "2024-05-03": 459}, "Daily", "Basis Points")
    frame = pd.concat([long.iloc[1:], old, new, short])
    before = rate_spread(frame, "10Y", "2Y", as_of="2024-05-20")
    after = rate_spread(frame, "10Y", "2Y")
    assert before.observation_date.tolist() == ["2024-05-01", "2024-05-02", "2024-05-03"]
    assert before.spread_bps.dropna().tolist() == pytest.approx([-10])
    assert after.spread_bps.dropna().tolist() == pytest.approx([0])
    assert after.long_vintage_date.iloc[0] == "2024-05-21"
    with pytest.raises(ValueError, match="unit"):
        rate_spread(frame.assign(unit="Percent Change"), "10Y", "2Y")
    with pytest.raises(ValueError, match="common"):
        rate_spread(pd.concat([long.iloc[1:], short]), "10Y", "2Y")
    with pytest.raises(ValueError, match="frequency"):
        rate_spread(pd.concat([long, short.assign(frequency="Monthly")]), "10Y", "2Y")


def test_public_csv_needs_explicit_metadata_and_has_no_as_of(monkeypatch):
    class Reply:
        def raise_for_status(self):
            pass

    def get(url, *, params, timeout):
        reply = Reply()
        name = params["id"]
        value = "5" if name == "A" else "4.5"
        reply.text = f"DATE,{name}\n2024-01-01,4\n2024-02-01,{value}\n"
        return reply

    monkeypatch.setattr(fred.requests, "get", get)
    frame = (
        data.macro(["FRED:A", "FRED:B"], start="2024-01-01", end="2024-03-01", source="fred_csv")
        .require_complete()
        .frame
    )
    with pytest.raises(ValueError, match="fred_csv"):
        macro_snapshot(frame, as_of="2024-02-01")
    with pytest.raises(ValueError, match="unit"):
        rate_spread(frame, "FRED:A", "FRED:B")
    with pytest.raises(ValueError, match="frequency"):
        macro_changes(frame, unit="Percent")
    out = macro_changes(frame, frequency="Monthly", unit="Percent")
    assert out.mom.dropna().tolist() == [0.25, 0.125]
    assert out.mom_diff.dropna().tolist() == [1, 0.5]
    spreads = rate_spread(frame, "FRED:A", "FRED:B", unit="Percent")
    assert spreads.spread_bps.tolist() == [0.0, 50.0]
