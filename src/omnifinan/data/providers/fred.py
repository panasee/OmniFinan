"""FRED/ALFRED observations. Vintage dates have no intraday precision."""

import csv
import math
import os
from datetime import date, time, timedelta
from io import StringIO
from zoneinfo import ZoneInfo

import pandas as pd
import requests

from ..contracts import DataError, MissingConfiguration, Query, UnsupportedQuery

_COLUMNS = [
    "source_id",
    "series_id",
    "observation_date",
    "value",
    "unit",
    "frequency",
    "seasonal_adjustment",
    "vintage_date",
    "vintage_end",
    "available_at",
]


def fetch_latest_csv(q: Query) -> pd.DataFrame:
    """Explicit keyless view. The public graph export contains no vintage or units."""
    if q.as_of is not None or q.versions != "latest_visible":
        raise UnsupportedQuery("FRED CSV contains only current values, no historical vintages")
    code = q.subject.removeprefix("FRED:")
    params = {
        "id": code,
        "cosd": q.start.date().isoformat(),
        "coed": (q.end.date() - timedelta(days=1)).isoformat(),
    }
    try:
        response = requests.get(
            "https://fred.stlouisfed.org/graph/fredgraph.csv", params=params, timeout=30
        )
        response.raise_for_status()
    except requests.RequestException as exc:
        raise DataError(f"FRED CSV request failed for {code}") from exc
    rows = csv.reader(StringIO(response.text.lstrip("\ufeff")), strict=True)
    records = []
    seen = set()
    try:
        header = next(rows, None)
        if header not in (["observation_date", code], ["DATE", code]):
            raise DataError(f"Unexpected FRED CSV header for {code}")
        for raw_day, raw_value in rows:
            day = date.fromisoformat(raw_day)
            if day in seen or not q.start.date() <= day < q.end.date():
                raise DataError(f"Duplicate or unexpected FRED observation: {day}")
            seen.add(day)
            value = None if raw_value in ("", ".") else float(raw_value)
            if value is not None and not math.isfinite(value):
                raise DataError(f"Invalid FRED CSV value for {code}")
            records.append(
                dict(
                    source_id=code,
                    series_id=q.subject,
                    value=value,
                    observation_date=day.isoformat(),
                )
            )
    except (ValueError, csv.Error) as exc:
        raise DataError(f"Malformed FRED CSV for {code}") from exc
    return pd.DataFrame(records, columns=_COLUMNS).sort_values(
        "observation_date", ignore_index=True
    )


def _get(endpoint: str, **params) -> dict:
    key = os.getenv("FRED_API_KEY", "").strip()
    if not key:
        raise MissingConfiguration("FRED_API_KEY is required for FRED vintage queries")
    # Do not pass through HTTP exceptions, which include the API key in the URL.
    try:
        response = requests.get(
            f"https://api.stlouisfed.org/fred/{endpoint}",
            params={**params, "api_key": key, "file_type": "json"},
            timeout=30,
        )
        response.raise_for_status()
        payload = response.json()
    except requests.RequestException as exc:
        status = exc.response.status_code if exc.response is not None else type(exc).__name__
        raise DataError(f"FRED {endpoint} request failed ({status})") from None
    if not isinstance(payload, dict) or "error_code" in payload:
        raise DataError(f"Invalid FRED {endpoint} response")
    return payload


def _observations(params: dict):
    offset = 0
    expected_total = None
    while True:
        page = _get("series/observations", **params, output_type=1, offset=offset)
        rows, total = page["observations"], int(page["count"])
        if expected_total is None:
            expected_total = total
        if (
            not isinstance(rows, list)
            or int(page["offset"]) != offset
            or total != expected_total
            or total < offset + len(rows)
        ):
            raise DataError("Inconsistent FRED pagination")
        yield from rows
        offset += len(rows)
        if offset == total:
            return
        if not rows:
            raise DataError("Incomplete FRED observations page")


def fetch_macro(q: Query) -> pd.DataFrame:
    """Select FRED observations in [start, end) by observation date, inclusive as_of day.

    Keep the complete real-time interval up to the cutoff, so realtime_start
    identifies the actual vintage rather than the queried day. Missing '.' values
    remain null. available_at stays null because FRED provides a date, not a time.
    """
    if q.as_of is not None and q.as_of_date is None:
        raise UnsupportedQuery("FRED has date-only vintages; provide a date, not an instant")
    if q.start.time() != time.min or q.end.time() != time.min:
        raise UnsupportedQuery("FRED observation windows require date boundaries")
    code = q.subject.removeprefix("FRED:")
    cutoff = (q.as_of_date or q.now.astimezone(ZoneInfo("America/Chicago")).date()).isoformat()
    base = dict(series_id=code, realtime_start="1776-07-04", realtime_end=cutoff)
    start = q.start.date().isoformat()
    end = (q.end.date() - timedelta(days=1)).isoformat()
    try:
        metadata = _get("series", **base)["seriess"]
        if not metadata:
            raise UnsupportedQuery(f"No metadata for {code} at {cutoff}")
        params = dict(**base, observation_start=start, observation_end=end)
        versions = {}
        for row in _observations(params):
            observed = date.fromisoformat(row["date"]).isoformat()
            vintage = date.fromisoformat(row["realtime_start"]).isoformat()
            through = date.fromisoformat(row["realtime_end"]).isoformat()
            if not start <= observed <= end or vintage > cutoff:
                continue
            if through < vintage:
                raise DataError(f"Invalid real-time window for {code}")
            if q.versions == "latest_visible" and through < cutoff:
                continue
            # Units can change (e.g. a rebase). Never apply today's metadata to old facts.
            units = {
                (m["units"], m["frequency"], m["seasonal_adjustment"])
                for m in metadata
                if m["id"] == code and m["realtime_start"] <= vintage <= m["realtime_end"]
            }
            if len(units) != 1:
                raise DataError(f"Cannot determine unique metadata for {code} at {vintage}")
            unit, frequency, adjustment = units.pop()
            value = None if row["value"] == "." else float(row["value"])
            if value is not None and not math.isfinite(value):
                raise DataError(f"Non-finite FRED observation for {code}")
            record = {
                "source_id": code,
                "series_id": q.subject,
                "observation_date": observed,
                "value": value,
                "unit": unit,
                "frequency": frequency,
                "seasonal_adjustment": adjustment,
                "vintage_date": vintage,
                "vintage_end": min(cutoff, through),
                "available_at": None,
            }
            key = (observed, vintage if q.versions == "all" else cutoff)
            if key in versions and versions[key] != record:
                raise DataError(f"Conflicting FRED vintages for {code} on {observed}")
            versions[key] = record
    except (KeyError, TypeError, ValueError) as exc:
        raise DataError(f"Malformed FRED series response for {code}") from exc
    return pd.DataFrame([versions[k] for k in sorted(versions)], columns=_COLUMNS)
