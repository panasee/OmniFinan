"""SEC filings and company-wide XBRL facts, with EDGAR acceptance as the cutoff clock."""

import math
import os
from collections import deque
from datetime import date, time, timedelta
from threading import Lock
from time import monotonic, sleep

import pandas as pd
import requests

from ..contracts import DataError, MissingConfiguration, Query, UnsupportedQuery

_FILINGS = [
    "source_id",
    "issuer_id",
    "accession",
    "form",
    "item_codes",
    "results_item",
    "period_end",
    "filed_date",
    "accepted_at",
    "url",
]
_FACTS = [
    "source_id",
    "issuer_id",
    "taxonomy",
    "concept",
    "period_start",
    "period_end",
    "period",
    "unit",
    "dimensions",
    "value",
    "accession",
    "form",
    "filed_date",
    "available_at",
    "url",
]
_CIK_WIDTH = 10
_QUARTER_DAYS = range(80, 101)
_YEAR_DAYS = range(350, 381)
_request_lock = Lock()
_requests: deque[float] = deque(maxlen=10)


def _get(url: str) -> dict:
    agent = os.getenv("SEC_USER_AGENT", "").strip()
    if not agent:
        raise MissingConfiguration(
            "Set SEC_USER_AGENT to a descriptive user agent with contact information"
        )
    # Keep even paginated, multi-issuer lookups below SEC's ten requests/second.
    with _request_lock:
        if len(_requests) == _requests.maxlen:
            delay = 1 - (monotonic() - _requests[0])
            if delay > 0:
                sleep(delay)
        _requests.append(monotonic())
    try:
        response = requests.get(url, headers={"User-Agent": agent}, timeout=30)
        response.raise_for_status()
        payload = response.json()
    except requests.RequestException as exc:
        status = exc.response.status_code if exc.response is not None else type(exc).__name__
        raise DataError(f"SEC request failed ({status})") from None
    if not isinstance(payload, dict):
        raise DataError("Invalid SEC JSON response")
    return payload


def _issuer(q: Query) -> str:
    if q.start.time() != time.min or q.end.time() != time.min:
        raise UnsupportedQuery("SEC windows require date boundaries")
    if q.subject.isdecimal():
        if len(q.subject) > _CIK_WIDTH or int(q.subject) == 0:
            raise UnsupportedQuery(f"Invalid SEC issuer {q.subject}")
        return q.subject.zfill(_CIK_WIDTH)
    # Tickers resolve to today's issuer. CIK is the stable issuer identity.
    mapping = _get("https://www.sec.gov/files/company_tickers.json")
    ids = {
        str(entry["cik_str"]).zfill(_CIK_WIDTH)
        for entry in mapping.values()
        if entry["ticker"] == q.subject.upper()
    }
    if len(ids) != 1:
        raise UnsupportedQuery(f"No unambiguous SEC issuer for {q.subject}; supply a CIK")
    return ids.pop()


def _submissions(cik: str, start: str, end: str):
    base = "https://data.sec.gov/submissions/"
    doc = _get(f"{base}CIK{cik}.json")
    if str(doc["cik"]).zfill(_CIK_WIDTH) != cik:
        raise DataError(f"SEC submissions issuer mismatch for {cik}")
    filings = doc["filings"]
    yield filings["recent"]
    for part in filings["files"]:
        if part["filingFrom"] <= end and part["filingTo"] >= start:
            yield _get(base + part["name"])


def _visible(q: Query, accepted: pd.Timestamp) -> bool:
    if q.as_of_date is not None:
        return accepted.tz_convert("America/New_York").date() <= q.as_of_date
    return q.as_of is None or accepted <= q.as_of


def _filing_rows(q: Query, cik: str, first: str, last: str, wanted: set[str] | None = None):
    forms = q.options.get("forms", ())
    for page in _submissions(cik, first, last):
        # Keep absent item metadata distinct from a reported list without Item 2.02.
        items = page.get("items", [None] * len(page["form"]))
        for accn, form, filed, when, period_end, raw_items in zip(
            page["accessionNumber"],
            page["form"],
            page["filingDate"],
            page["acceptanceDateTime"],
            page["reportDate"],
            items,
            strict=True,
        ):
            if wanted is not None:
                if accn not in wanted:
                    continue
            elif not first <= filed <= last or (forms and form not in forms):
                continue
            accepted = pd.Timestamp(when)
            if pd.isna(accepted) or accepted.tz is None:
                raise DataError(f"Missing timezone-aware SEC acceptance time for {accn}")
            accepted = accepted.tz_convert("UTC")
            if wanted is None and not _visible(q, accepted):
                continue
            if raw_items is not None and not isinstance(raw_items, str):
                raise DataError(f"Invalid SEC item codes for {accn}")
            codes = (
                tuple(code.strip() for code in raw_items.split(",") if code.strip())
                if raw_items is not None
                else None
            )
            yield {
                "source_id": accn,
                "item_codes": codes,
                "results_item": (
                    "2.02" in codes if form in {"8-K", "8-K/A"} and codes is not None else None
                ),
                "issuer_id": cik,
                "accession": accn,
                "form": form,
                "period_end": period_end or None,
                "filed_date": filed,
                "accepted_at": accepted,
                "url": (
                    f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/"
                    f"{accn.replace('-', '')}/{accn}-index.htm"
                ),
            }


def fetch_filings(q: Query) -> pd.DataFrame:
    """Filter by filingDate in [start, end), then by acceptanceDateTime <= as_of."""
    try:
        cik = _issuer(q)
        first = q.start.date().isoformat()
        last = (q.end.date() - timedelta(days=1)).isoformat()
        records = list(_filing_rows(q, cik, first, last))
    except (KeyError, TypeError, ValueError) as exc:
        raise DataError(f"Malformed SEC submissions for {q.subject}") from exc
    result = pd.DataFrame(records, columns=_FILINGS).drop_duplicates()
    if result["accession"].duplicated().any():
        raise DataError(f"Conflicting SEC filing records for {cik}")
    return result.sort_values(["accepted_at", "accession"], ignore_index=True)


def _period(start: str | None, end: str) -> str:
    """Classify actual duration. Filing fiscal-period tags also label YTD and comparative facts."""
    if start is None:
        return "instant"
    days = (date.fromisoformat(end) - date.fromisoformat(start)).days + 1
    if days <= 0:
        raise DataError("Reversed XBRL fact period")
    if days in _QUARTER_DAYS:
        return "quarterly"
    if days in _YEAR_DAYS:
        return "annual"
    return "other"


def _facts(q: Query, cik: str, period: str):
    doc = _get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json")
    if str(doc["cik"]).zfill(_CIK_WIDTH) != cik:
        raise DataError(f"SEC companyfacts issuer mismatch for {cik}")
    start, end = q.start.date().isoformat(), q.end.date().isoformat()
    for item in q.options["concepts"]:
        taxonomy, _, concept = item.rpartition(":")
        if not taxonomy:
            taxonomy = "us-gaap"
        if concept not in doc["facts"].get(taxonomy, {}):
            raise UnsupportedQuery(f"Unknown SEC concept {taxonomy}:{concept} for {cik}")
        for unit, points in doc["facts"][taxonomy][concept]["units"].items():
            for point in points:
                if not start <= point["end"] < end:
                    continue
                kind = _period(point.get("start"), point["end"])
                if period not in {"all", kind}:
                    continue
                if isinstance(point["val"], bool) or not math.isfinite(point["val"]):
                    raise DataError(f"Invalid SEC fact value for {concept}")
                yield {
                    "source_id": point["accn"],
                    "issuer_id": cik,
                    "taxonomy": taxonomy,
                    "concept": concept,
                    "period_start": point.get("start"),
                    "period_end": point["end"],
                    "period": kind,
                    "unit": unit,
                    "dimensions": None,
                    "value": point["val"],
                    "accession": point["accn"],
                    "form": point["form"],
                    "filed_date": point["filed"],
                }


def fetch_facts(q: Query) -> pd.DataFrame:
    """Read raw, entity-wide facts by period end in [start, end); retain original units.

    Concepts accept 'taxonomy:Name' or a bare US-GAAP name. Availability uses
    EDGAR acceptance, not fiscal period end or a presumed midnight filing time.
    """
    period = q.options.get("period", "all")
    if period not in {"all", "instant", "quarterly", "annual"}:
        raise UnsupportedQuery("SEC period must be all, instant, quarterly or annual")
    if not q.options.get("concepts"):
        raise UnsupportedQuery("Specify at least one SEC concept")
    try:
        cik = _issuer(q)
        facts = list(_facts(q, cik, period))
        if not facts:
            return pd.DataFrame(columns=_FACTS)
        dates = [row["filed_date"] for row in facts]
        wanted = {row["accession"] for row in facts}
        # Fetch later filings too: they can restate an earlier period.
        filings = {}
        for row in _filing_rows(q, cik, min(dates), max(dates), wanted):
            accn = row["accession"]
            if accn in filings and filings[accn] != row:
                raise DataError(f"Conflicting SEC filings for {accn}")
            filings[accn] = row
        if wanted - filings.keys():
            raise DataError(f"SEC submissions missing acceptance times for {cik}")
    except (KeyError, TypeError, ValueError) as exc:
        raise DataError(f"Malformed SEC facts or submissions for {q.subject}") from exc

    visible = []
    for fact in facts:
        filing = filings[fact["accession"]]
        if _visible(q, filing["accepted_at"]):
            visible.append({**fact, "available_at": filing["accepted_at"], "url": filing["url"]})
    frame = pd.DataFrame(visible, columns=_FACTS).drop_duplicates()
    identity = ["taxonomy", "concept", "period_start", "period_end", "unit"]
    frame = frame.sort_values(["period_end", "available_at", "accession"])
    if frame.duplicated([*identity, "available_at"]).any():
        raise DataError(f"Conflicting SEC fact versions for {cik}")
    if q.versions == "latest_visible":
        frame = frame.drop_duplicates(identity, keep="last")
    return frame.reset_index(drop=True)
