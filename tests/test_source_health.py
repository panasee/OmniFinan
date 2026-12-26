"""Probe routing and result semantics without contacting a provider."""

import inspect
import json
from datetime import UTC, datetime, timedelta

import pandas as pd
import pytest

from omnifinan.data import (
    DataError,
    DataResult,
    IncompleteData,
    MissingConfiguration,
    UnsupportedQuery,
    queries,
    source_health,
)

SECRET = "private-test-value"


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def forbid(*args, **kwargs):
        pytest.fail("Unexpected provider request")

    for name in ("SEC_USER_AGENT", "FRED_API_KEY", "APCA_API_KEY_ID", "APCA_API_SECRET_KEY"):
        monkeypatch.delenv(name, raising=False)
    for pair in queries._READERS:
        monkeypatch.setitem(queries._READERS, pair, forbid)
    monkeypatch.setattr(queries, "fetch_headlines", forbid)
    monkeypatch.setattr("requests.sessions.Session.request", forbid)


def _result(*, rows=1, complete=True):
    frame = pd.DataFrame({"value": range(rows)})
    return DataResult(frame, {}, {"sample": {"complete": complete}}, [])


def test_offline_matches_capabilities_and_checks_only_presence(monkeypatch):
    monkeypatch.setenv("SEC_USER_AGENT", "   ")
    monkeypatch.setenv("FRED_API_KEY", SECRET)
    entries = source_health()
    assert SECRET not in json.dumps(entries, allow_nan=False)
    for entry, capability in zip(entries, queries.capabilities(), strict=True):
        for key in ("source", "dataset", "credential"):
            assert entry[key] == capability[key]
        missing = entry["source"] in {"sec", "alpaca"}
        assert entry["status"] == ("missing_config" if missing else "unverified")
        assert entry["probe"] is entry["rows"] is entry["error"] is None
        assert datetime.fromisoformat(entry["checked_at"]).tzinfo == UTC
    assert {row["source"] for row in source_health(dataset="macro")} == {"fred", "fred_csv"}
    assert {row["dataset"] for row in source_health("sec")} == {"filings", "facts"}


def test_live_requires_an_explicit_pair():
    for pair in ((None, None), ("yahoo", None), (None, "funding"), ("", "headlines")):
        with pytest.raises(ValueError, match="both source and dataset"):
            source_health(*pair, live=True)
    for live in (False, True):
        with pytest.raises(UnsupportedQuery) as invalid:
            source_health("binance", "facts", live=live)
        assert invalid.value.as_dict()["dataset"] == "facts"
    with pytest.raises(TypeError, match="boolean"):
        source_health("binance", "funding", live="false")


@pytest.mark.parametrize(
    "source,dataset", [("sec", "facts"), ("fred", "macro"), ("alpaca", "bars")]
)
def test_missing_config_prevents_live_call(monkeypatch, source, dataset):
    monkeypatch.setattr(queries, dataset, lambda **kw: pytest.fail("Probe should be skipped"))
    (row,) = source_health(source, dataset, live=True)
    assert row["status"] == "missing_config"
    assert row["credential"] == queries.capabilities(source, dataset)[0]["credential"]
    assert row["rows"] is row["probe"] is None
    assert row["error"]["code"] == "missing_config"
    assert row["error"]["source"] == source


@pytest.mark.parametrize("entry", queries.capabilities())
def test_live_probes_call_the_expected_public_signature_once(monkeypatch, entry):
    source, dataset = entry["source"], entry["dataset"]
    if entry["credential"]:
        for key in entry["credential"].split(","):
            monkeypatch.setenv(key, SECRET)
    signature = inspect.signature(getattr(queries, dataset))
    calls = []

    def query(**kwargs):
        signature.bind(**kwargs)
        calls.append(kwargs)
        return _result()

    monkeypatch.setattr(queries, dataset, query)
    (row,) = source_health(source, dataset, live=True)
    assert SECRET not in json.dumps(row, allow_nan=False)
    assert row["source"] == source and row["dataset"] == dataset
    assert row["status"] == "ok" and row["rows"] == 1 and row["error"] is None
    assert calls == [row["probe"]]
    probe = row["probe"]
    if "source" in signature.parameters:
        assert probe["source"] == source
    if dataset == "bars":
        assert probe["cache"] is False
    if source == "binance":
        start, end = (datetime.fromisoformat(probe[key]) for key in ("start", "end"))
        assert start < end <= datetime.fromisoformat(row["checked_at"]) - timedelta(hours=2)
        assert start.tzinfo == end.tzinfo == UTC


@pytest.mark.parametrize("complete,expected", [(True, "empty"), (False, "incomplete")])
def test_table_outcomes(monkeypatch, complete, expected):
    monkeypatch.setattr(queries, "funding", lambda **kw: _result(rows=0, complete=complete))
    (row,) = source_health("binance", "funding", live=True)
    assert row["status"] == expected and row["rows"] == 0
    if not complete:
        assert row["error"]["code"] == "incomplete"


@pytest.mark.parametrize(
    "problem,expected",
    [
        (DataError, "error"),
        (IncompleteData, "incomplete"),
        (MissingConfiguration, "missing_config"),
    ],
)
def test_typed_failure_is_redacted_and_never_retried(monkeypatch, problem, expected):
    monkeypatch.setenv("FRED_API_KEY", SECRET)
    calls = []

    def fetch(request):
        calls.append(request.subject)
        raise problem(f"Failure {SECRET}", issues=[{"reason": SECRET}])

    monkeypatch.setitem(queries._READERS, ("fred", "macro"), fetch)
    (row,) = source_health("fred", "macro", live=True)
    assert calls == ["FRED:UNRATE"]
    assert SECRET not in json.dumps(row, allow_nan=False)
    assert row["status"] == expected and row["rows"] is None
    assert row["error"]["code"] == problem.code
    assert row["error"]["hint"] == problem.hint
    assert row["error"]["source"] == "fred"
    assert row["error"]["dataset"] == "macro" and row["error"]["subject"] == calls[0]


def test_unexpected_errors_are_not_converted_to_health_status(monkeypatch):
    def query(**kwargs):
        raise ValueError("broken probe")

    monkeypatch.setattr(queries, "headlines", query)
    with pytest.raises(ValueError, match="broken probe"):
        source_health("fed", "headlines", live=True)
