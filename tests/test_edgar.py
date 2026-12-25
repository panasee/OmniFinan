from dataclasses import replace
from datetime import UTC, date, datetime

import pandas as pd
import pytest

from omnifinan.data.contracts import DataError, Query, UnsupportedQuery
from omnifinan.data.providers import edgar

CIK = "0000320193"
EARLY = "0000320193-24-000067"
LATE = "0000320193-24-000069"
REQUEST = Query(
    subject=CIK,
    start=datetime(2024, 5, 2, tzinfo=UTC),
    end=datetime(2024, 5, 4, tzinfo=UTC),
    as_of=datetime(2024, 5, 2, 21, tzinfo=UTC),
)


def _page():
    # Example EDGAR acceptance instants. Financial values below are synthetic.
    return {
        "accessionNumber": [EARLY, LATE],
        "form": ["8-K", "10-Q"],
        "filingDate": ["2024-05-02", "2024-05-03"],
        "acceptanceDateTime": ["2024-05-02T20:30:34.000Z", "2024-05-02T22:04:25.000Z"],
        "reportDate": ["2024-05-02", "2024-03-30"],
    }


def _install(monkeypatch, points=None):
    page = _page()
    posted = []

    def get(url):
        posted.append(url)
        if url.endswith("company_tickers.json"):
            return {"0": {"ticker": "AAPL", "cik_str": 320193}}
        if url.endswith(f"/companyfacts/CIK{CIK}.json"):
            return {"cik": 320193, "facts": {"us-gaap": {"Revenues": {"units": {"USD": points}}}}}
        if url.endswith(f"/submissions/CIK{CIK}.json"):
            return {
                "cik": CIK,
                "filings": {
                    "recent": {k: v[1:] for k, v in page.items()},
                    "files": [
                        {"filingFrom": "2024-05-02", "filingTo": "2024-05-02", "name": "part.json"},
                        {"filingFrom": "1994-01-01", "filingTo": "1999-01-01", "name": "old.json"},
                    ],
                },
            }
        assert url.endswith("/part.json")
        return {k: v[:1] for k, v in page.items()}

    monkeypatch.setattr(edgar, "_get", get)
    return page, posted


def test_form_8k_results_item_requires_explicit_item_and_eligible_form(monkeypatch):
    page, _ = _install(monkeypatch)
    later = replace(REQUEST, as_of=datetime(2024, 5, 3, tzinfo=UTC))
    assert edgar.fetch_filings(later).results_item.isna().all()
    page["items"] = ["2.02, 9.01", "2.02"]
    filings = edgar.fetch_filings(later)
    assert filings.iloc[0].item_codes == ("2.02", "9.01")
    assert filings.iloc[0].results_item
    assert pd.isna(filings.iloc[1].results_item)
    page["items"] = ["12.02,9.01", ""]
    assert not edgar.fetch_filings(later).iloc[0].results_item
    page["items"] = ["2.02"]
    with pytest.raises(DataError, match="Malformed SEC"):
        edgar.fetch_filings(later)


def test_apple_cutoff_and_historical_page(monkeypatch):
    _, posted = _install(monkeypatch)
    frame = edgar.fetch_filings(replace(REQUEST, subject="AAPL"))
    assert posted[-1].endswith("part.json")
    assert frame.accession.tolist() == [EARLY]
    assert frame.iloc[0].accepted_at == pd.Timestamp("2024-05-02T20:30:34Z")
    assert frame.iloc[0].url.endswith(f"{EARLY}-index.htm")
    later = replace(REQUEST, as_of=datetime(2024, 5, 2, 22, 4, 25, tzinfo=UTC))
    assert edgar.fetch_filings(later).accession.tolist() == [EARLY, LATE]
    assert edgar.fetch_filings(replace(later, options={"forms": ("10-Q",)})).accession.tolist() == [
        LATE
    ]
    assert edgar.fetch_filings(
        replace(later, end=datetime(2024, 5, 3, tzinfo=UTC))
    ).accession.tolist() == [EARLY]


def test_date_cutoff_uses_new_york_and_rejects_missing_time(monkeypatch):
    page, _ = _install(monkeypatch)
    page["acceptanceDateTime"][-1] = "2024-05-03T02:00:00Z"
    q = replace(REQUEST, as_of_date=date(2024, 5, 2))
    assert edgar.fetch_filings(q).accession.tolist() == [EARLY, LATE]
    page["acceptanceDateTime"][-1] = ""
    with pytest.raises(DataError, match="acceptance time"):
        edgar.fetch_filings(q)


def _facts(**kwargs):
    return replace(
        REQUEST,
        start=datetime(2024, 1, 1, tzinfo=UTC),
        end=datetime(2024, 4, 1, tzinfo=UTC),
        options={"concepts": ("Revenues",), **kwargs},
    )


def _points():
    first = {
        "start": "2024-01-01",
        "end": "2024-03-30",
        "val": 10,
        "form": "8-K",
        "filed": "2024-05-02",
        "accn": EARLY,
    }
    restated = {**first, "val": 12, "form": "10-Q", "filed": "2024-05-03", "accn": LATE}
    return [restated, first, {**restated, "start": "2023-10-01", "val": 20}]


def test_version_filter_precedes_latest_selection_and_separates_durations(monkeypatch):
    _install(monkeypatch, _points())
    q = _facts()
    assert edgar.fetch_facts(q).value.tolist() == [10]
    assert edgar.fetch_facts(replace(q, versions="all")).value.tolist() == [10]
    later = replace(q, as_of=None)
    assert edgar.fetch_facts(later).value.tolist() == [12, 20]
    quarters = replace(_facts(period="quarterly"), as_of=None, versions="all")
    assert edgar.fetch_facts(quarters).value.tolist() == [10, 12]
    assert edgar.fetch_facts(replace(q, as_of=q.end)).empty


def test_facts_fail_on_missing_or_ambiguous_versions(monkeypatch):
    points = _points()
    _install(monkeypatch, points)
    points.append({**points[1], "val": 0})
    with pytest.raises(DataError, match="Conflicting"):
        edgar.fetch_facts(_facts())
    points[-1]["accn"] = "unknown"
    with pytest.raises(DataError, match="missing acceptance"):
        edgar.fetch_facts(_facts())
    with pytest.raises(UnsupportedQuery, match="Unknown SEC concept"):
        edgar.fetch_facts(_facts(concepts=("us-gaap:Missing",)))


def test_no_contact_no_request(monkeypatch):
    monkeypatch.delenv("SEC_USER_AGENT", raising=False)
    with pytest.raises(DataError, match="SEC_USER_AGENT"):
        edgar.fetch_filings(REQUEST)
