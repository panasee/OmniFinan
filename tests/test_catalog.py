import inspect
import json
from datetime import date

import numpy as np
import pandas as pd
import pytest

from omnifinan import catalog, data, research


def test_describe_follows_exports_and_live_signatures_offline(monkeypatch):
    def forbid_network(*args, **kwargs):
        pytest.fail("Discovery must be offline")

    monkeypatch.setattr("requests.sessions.Session.request", forbid_network)
    monkeypatch.setenv("FRED_API_KEY", "private-test-value")
    entries = catalog.describe()
    assert "private-test-value" not in json.dumps(entries, allow_nan=False)
    exports = {
        f"{prefix}.{name}": getattr(module, name)
        for prefix, module in (("data", data), ("research", research))
        for name in module.__all__
        if inspect.isfunction(getattr(module, name))
    }
    assert entries.keys() == exports.keys()
    for name, function in exports.items():
        item = entries[name]
        signature = inspect.signature(function)
        assert item["name"] == name and item["summary"]
        assert item["signature"] == str(signature)
        assert item["notes"] == inspect.getdoc(function).partition("\n\n")[2]
        assert list(item["parameters"]) == list(signature.parameters)

    bars = catalog.describe("data.bars")
    assert bars == entries["data.bars"]
    assert 'versions="all"' in entries["data.facts"]["notes"]
    assert "allow_partial=True" in entries["data.macro"]["notes"]
    assert "settlement schedule" in entries["data.funding"]["notes"]
    assert "include_obv=False" in entries["research.technical_indicators"]["notes"]
    assert "lag" in entries["research.validate_factor"]["notes"]
    assert bars["parameters"]["source"]["required"]
    assert bars["parameters"]["source"]["kind"] == "KEYWORD_ONLY"
    assert bars["parameters"]["price_basis"]["default"] is None
    assert bars["result_fields"] == ["frame", "meta", "coverage", "issues"]
    assert bars["result_hint"] == entries["research.returns"]["result_hint"]
    assert entries["data.filings"]["parameters"]["forms"]["default"] == []
    for dataset in ("bars", "macro", "headlines"):
        capabilities = data.capabilities(dataset=dataset)
        assert entries[f"data.{dataset}"]["sources"] == json.loads(json.dumps(capabilities))
    assert entries["research.market_monitor"]["result_fields"] == ["metrics", "internals", "hits"]
    with pytest.raises(ValueError, match="Unknown public function"):
        catalog.describe("data.DataResult")


def test_data_summary_keeps_coverage_and_issues_even_without_rows():
    timestamp = pd.Timestamp("2026-01-02T15:30:00+08:00")
    result = data.DataResult(
        pd.DataFrame({"value": [0.0, np.nan], "at": [timestamp, pd.NaT]}),
        {"fetched_at": timestamp},
        {"a": {"complete": True}, "b": {"complete": False, "missing": (timestamp,)}},
        [{"subject": "b", "code": "incomplete"}],
    )
    summary = catalog.summarize(result, limit=0)
    json.dumps(summary, allow_nan=False)
    assert summary["complete"] is False
    assert summary["meta"]["fetched_at"] == timestamp.isoformat()
    assert summary["coverage"]["b"]["missing"] == [timestamp.isoformat()]
    assert summary["issues"] == result.issues
    frame = summary["tables"]["frame"]
    assert frame["truncated"] and frame["preview"] == []
    assert frame["columns"] == ["value", "at"]
    assert frame["missing"] == {"value": 1, "at": 1}
    result.coverage["b"] = {"complete": True}
    assert not catalog.summarize(result)["complete"]
    result.issues.clear()
    assert catalog.summarize(result)["complete"]
    result.coverage.clear()
    assert not catalog.summarize(result)["complete"]


def test_preview_preserves_nested_financials_and_exposes_omitted_gaps():
    frame = pd.DataFrame(
        {
            "value": [0, np.inf, -np.inf, np.nan],
            "quarter_sources": [
                ((date(2025, 6, 30), np.int64(3), np.bool_(True), pd.NA),),
                (),
                (),
                (),
            ],
            "issues": [{}, {}, {"ratio": "nonpositive_denominator"}, {}],
            "ttm_reason": [None, None, "", "missing_quarter"],
            "status": ["visible", "visible", "visible", "missing_value"],
        }
    )
    original = frame.copy(deep=True)
    table = catalog.summarize(frame, limit=1)["tables"]["frame"]
    assert table["rows"] == len(frame) and table["truncated"]
    assert table["missing"]["value"] == 1 and table["nonfinite"] == {"value": 2}
    assert table["diagnostics"] == {
        "rows_with_issues": 1,
        "ttm_reason": {"missing_quarter": 1},
        "status": {"visible": 3, "missing_value": 1},
    }
    assert table["preview"][0]["quarter_sources"] == [["2025-06-30", 3, True, None]]
    full = catalog.summarize(frame)
    json.dumps(full, allow_nan=False)
    rows = full["tables"]["frame"]["preview"]
    assert [r["value"] for r in rows] == [0, "Infinity", "-Infinity", None]
    assert rows[2]["issues"] == {"ratio": "nonpositive_denominator"}
    pd.testing.assert_frame_equal(frame, original)


def test_indicator_diagnostics_distinguish_warmup_from_undefined_without_preview():
    frame = pd.DataFrame(
        {
            "rsi": [np.nan, np.nan, np.nan],
            "warmup": [("rsi", "adx"), ("rsi",), ()],
            "undefined": [(), (), ("rsi",)],
        }
    )
    table = catalog.summarize(frame, limit=0)["tables"]["frame"]
    assert table["missing"] == {"rsi": len(frame)}
    assert table["diagnostics"] == {"warmup": {"rsi": 2, "adx": 1}, "undefined": {"rsi": 1}}


def test_multi_table_previews_keep_sample_and_session_indexes():
    summary = pd.DataFrame({"rank_ic": [0.2, 0.1]}, index=pd.Index(["in", "out"], name="sample"))
    daily = pd.DataFrame(
        {"net_ret": [np.nan]}, index=pd.DatetimeIndex(["2026-01-02"], name="session_date")
    )
    empty = pd.DataFrame(columns=["instrument_id"])
    result = research.ValidationResult(summary, daily, empty, empty)
    output = catalog.summarize(result, limit=1)
    json.dumps(output, allow_nan=False)
    tables = output["tables"]
    assert set(tables) == {"summary", "daily", "labels", "targets"}
    assert tables["summary"]["preview"] == [{"sample": "in", "rank_ic": 0.2}]
    assert tables["summary"]["truncated"]
    assert tables["daily"]["index_columns"] == ["session_date"]
    assert tables["daily"]["preview"][0]["session_date"] == "2026-01-02T00:00:00"
    assert not tables["targets"]["truncated"]
    monitor = catalog.summarize(research.MonitorResult(daily, daily, empty))
    assert set(monitor["tables"]) == {"metrics", "internals", "hits"}
    assert monitor["tables"]["hits"]["rows"] == 0


def test_preview_rejects_ambiguous_columns_and_invalid_requests():
    frame = pd.DataFrame([[1, 2]], columns=["a", "a"])
    with pytest.raises(ValueError, match="unique"):
        catalog.summarize(frame)
    for limit in (-1, True, 2.5):
        with pytest.raises(ValueError, match="limit"):
            catalog.summarize(frame, limit=limit)
    with pytest.raises(TypeError, match="Unsupported result type"):
        catalog.summarize(None)
