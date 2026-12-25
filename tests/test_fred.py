from dataclasses import replace
from datetime import UTC, date, datetime

import pandas as pd
import pytest
import requests

from omnifinan.data.contracts import DataError, Query, UnsupportedQuery
from omnifinan.data.providers import fred

CODE = "A191RL1Q225SBEA"
REQUEST = Query(
    subject=f"FRED:{CODE}",
    start=datetime(2024, 1, 1, tzinfo=UTC),
    end=datetime(2024, 4, 1, tzinfo=UTC),
    as_of_date=date(2024, 5, 15),
)
FIRST = {
    "date": "2024-01-01",
    "value": "1.6",
    "realtime_start": "2024-04-25",
    "realtime_end": "2024-05-29",
}
SECOND = {**FIRST, "value": "1.3", "realtime_start": "2024-05-30", "realtime_end": "9999-12-31"}


def _install(monkeypatch, rows):
    calls = []

    def get(endpoint, **params):
        calls.append((endpoint, params))
        if endpoint == "series":
            return {
                "seriess": [
                    {
                        "id": CODE,
                        "realtime_start": "1991-01-01",
                        "realtime_end": "9999-12-31",
                        "frequency": "Quarterly",
                        "units": "Percent Change from Preceding Period",
                        "seasonal_adjustment": "Seasonally Adjusted Annual Rate",
                    }
                ]
            }
        assert endpoint == "series/observations"
        offset = params["offset"]
        return {"count": len(rows), "offset": offset, "observations": rows[offset : offset + 1]}

    monkeypatch.setattr(fred, "_get", get)
    return calls


def test_filter_revisions_exactly_including_cutoff_and_paginate(monkeypatch):
    calls = _install(monkeypatch, [SECOND, FIRST])
    gdp = fred.fetch_macro(REQUEST)
    assert gdp.value.tolist() == [1.6]
    assert gdp.iloc[0].vintage_date == "2024-04-25"
    assert gdp.iloc[0].vintage_end == "2024-05-15"
    assert gdp.iloc[0].available_at is None
    assert gdp.iloc[0].frequency == "Quarterly"
    assert [p["offset"] for _, p in calls[1:]] == [0, 1]
    assert calls[-1][1]["observation_end"] == "2024-03-31"
    assert calls[-1][1]["realtime_start"] == "1776-07-04"
    assert calls[-1][1]["realtime_end"] == "2024-05-15"
    later = replace(REQUEST, as_of_date=date(2024, 5, 30))
    assert fred.fetch_macro(later).value.tolist() == [1.3]
    assert fred.fetch_macro(replace(later, versions="all")).value.tolist() == [1.6, 1.3]
    assert fred.fetch_macro(replace(REQUEST, versions="all")).value.tolist() == [1.6]
    assert fred.fetch_macro(replace(REQUEST, as_of_date=date(2024, 4, 24))).empty


def test_missing_value_does_not_become_zero_or_revive_earlier_number(monkeypatch):
    _install(monkeypatch, [FIRST, {**SECOND, "value": "."}])
    gdp = fred.fetch_macro(replace(REQUEST, as_of_date=date(2024, 6, 1)))
    assert len(gdp) == 1
    assert pd.isna(gdp.iloc[0].value)


def test_pagination_rejects_changed_total_before_returning_incomplete_history(monkeypatch):
    _install(monkeypatch, [FIRST, SECOND])
    fetch = fred._get

    def changing_page(endpoint, **params):
        if params.get("offset") == 1:
            return {"count": 1, "offset": 1, "observations": []}
        return fetch(endpoint, **params)

    monkeypatch.setattr(fred, "_get", changing_page)
    with pytest.raises(DataError, match="pagination"):
        fred.fetch_macro(replace(REQUEST, as_of_date=date(2024, 6, 1), versions="all"))


def test_conflicting_vintage_and_intraday_rejected(monkeypatch):
    calls = _install(monkeypatch, [FIRST, {**FIRST, "value": "1.7"}])
    with pytest.raises(UnsupportedQuery, match="date-only"):
        fred.fetch_macro(replace(REQUEST, as_of=REQUEST.end, as_of_date=None))
    assert not calls
    with pytest.raises(DataError, match="Conflicting"):
        fred.fetch_macro(REQUEST)


def test_network_errors_redact_credentials(monkeypatch):
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    with pytest.raises(DataError, match="FRED_API_KEY"):
        fred.fetch_macro(REQUEST)
    monkeypatch.setenv("FRED_API_KEY", "not-a-real-key")

    def fail(url, *, params, timeout):
        raise requests.HTTPError(f"{url}?api_key={params['api_key']}")

    monkeypatch.setattr(requests, "get", fail)
    with pytest.raises(DataError, match="HTTPError") as exc:
        fred.fetch_macro(REQUEST)
    assert "not-a-real-key" not in str(exc.value)
