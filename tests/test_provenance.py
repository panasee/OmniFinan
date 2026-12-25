import json
import re
from datetime import date

import numpy as np
import pandas as pd
import pytest

from omnifinan import catalog, data
from omnifinan.data.providers import binance, us_market


def _source(frame):
    result = data.DataResult(frame, {}, {"a": {"complete": True}}, [])
    out = catalog.summarize(pd.DataFrame(), limit=0, inputs={"source": result})
    return out["provenance"]["inputs"]["source"]


def test_provenance_reports_declared_inputs_without_copying_their_rows(monkeypatch):
    monkeypatch.setenv("FRED_API_KEY", "secret-ignored")
    bars = data.DataResult(
        pd.DataFrame(
            {
                "close": [1.0, 2.0, 3.0],
                "fetched_at": ["2024-05-04T02:00:01Z", None, "2024-05-04T10:00:00+08:00"],
                "comment": "not-in-output",
            }
        ),
        {"source": "yahoo", "options": {"basis": "split_adjusted"}},
        {"a": {"complete": True}, "b": {"complete": False, "missing_count": np.int64(1)}},
        [{"subject": "b", "code": "incomplete"}],
    )
    events = data.DataResult(
        pd.DataFrame(columns=["fetched_at"]),
        {"scope": "latest_snapshot"},
        {"b": {"complete": True, "history_complete": False}},
        [],
    )
    parameters = {"period": 5, "options": [False, None, {"rate": 0.001}]}
    result = pd.DataFrame({"rsi": [80]})
    baseline = catalog.summarize(result)
    assert "provenance" not in baseline
    out = catalog.summarize(result, inputs={"bars": bars, "events": events}, parameters=parameters)
    text = json.dumps(out, allow_nan=False)
    assert "not-in-output" not in text and "secret-ignored" not in text
    assert json.loads(text) == out
    declared = out.pop("provenance")
    assert out == baseline
    assert declared["parameters"] == parameters
    parameters["options"].clear()
    assert declared["parameters"]["options"] == [False, None, {"rate": 0.001}]
    source = declared["inputs"]["bars"]
    assert not source["complete"]
    assert source["rows"] == len(bars.frame)
    assert source["meta"] == bars.meta
    assert source["coverage"] == bars.coverage
    assert source["issues"] == bars.issues
    assert source["fetched_at_min"] == "2024-05-04T02:00:00+00:00"
    assert source["fetched_at_max"] == "2024-05-04T02:00:01+00:00"
    other = declared["inputs"]["events"]
    assert other["complete"] and other["rows"] == 0
    assert other["coverage"]["b"]["history_complete"] is False
    assert other["fetched_at_min"] is other["fetched_at_max"] is None
    assert catalog.summarize(result, parameters={})["provenance"] == {"parameters": {}}


def test_fingerprint_covers_full_ordered_content_and_normalizes_json_values():
    frame = pd.DataFrame(
        {
            "close": [1.0, 2.0, 3.0],
            "details": [
                {"day": date(2024, 4, 5), "values": (pd.NA, np.int64(3))},
                [pd.Timestamp("2024-01-01T10:00:00Z"), np.nan],
                pd.NaT,
            ],
        }
    )
    digest = _source(frame)["sha256"]
    assert re.fullmatch(r"[a-f0-9]{64}", digest)
    reordered = frame[["details", "close"]].copy()
    reordered.at[0, "details"] = {"values": [None, 3], "day": date(2024, 4, 5)}
    reordered.index = pd.Index([7, 3, 8], name="row")
    reordered["fetched_at"] = pd.Timestamp("2024-06-01", tz="UTC")
    assert _source(reordered)["sha256"] == digest
    assert _source(frame.iloc[::-1])["sha256"] != digest
    assert _source(frame.rename(columns={"close": "open"}))["sha256"] != digest
    frame.loc[2, "close"] = np.nextafter(3.0, 4.0)
    assert _source(frame)["sha256"] != digest


@pytest.mark.parametrize("source", ["yahoo", "binance"])
def test_bars_fingerprint_survives_disk_cache_round_trip(source, monkeypatch, tmp_path):
    calls = []

    def history(symbol, query):
        calls.append(symbol)
        index = pd.DatetimeIndex(["2024-05-02"], tz="America/New_York")
        return pd.DataFrame(
            {"Open": 90, "High": 95, "Low": 89, "Close": 92.125, "Volume": 100},
            index=index,
        )

    def klines(query, url, params, time_key, step_ms):
        calls.append(params["symbol"])
        t = int(query.start.timestamp() * 1000)
        yield [t, 90, 95, 89, 92.125, 100, t + step_ms - 1, 9000, 50, 40, 3600, 0]

    monkeypatch.setattr(us_market, "_history", history)
    monkeypatch.setattr(binance, "_rows", klines)
    symbol = "US:STOCK:AAPL" if source == "yahoo" else "BINANCE:SPOT:BTC/USDT"
    opts = {"source": source, "start": "2024-05-02", "end": "2024-05-03", "cache": tmp_path}
    fresh = data.bars(symbol, **opts).require_complete()
    cached = data.bars(symbol, **opts).require_complete()
    assert len(calls) == 1
    summary = catalog.summarize(
        cached.frame[["close"]], inputs={"fresh": fresh, "cached": cached}, limit=0
    )
    inputs = json.loads(json.dumps(summary, allow_nan=False))["provenance"]["inputs"]
    assert inputs["fresh"]["sha256"] == inputs["cached"]["sha256"]


@pytest.mark.parametrize(
    "parameters",
    [
        [1],
        {1: True},
        {"arg": [(1, 2)]},
        {"at": date(2024, 5, 2)},
        {"x": np.int64(2)},
        {"x": object()},
    ],
)
def test_parameters_require_plain_json(parameters):
    with pytest.raises(TypeError, match="parameters"):
        catalog.summarize(pd.DataFrame(), parameters=parameters)


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_parameters_reject_nonfinite_numbers(value):
    with pytest.raises(ValueError, match="finite"):
        catalog.summarize(pd.DataFrame(), parameters={"x": [value]})


def test_invalid_sources_do_not_silently_disappear():
    for invalid in ([], {1: None}, {" ": None}, {"bars": pd.DataFrame()}):
        with pytest.raises(TypeError, match="inputs"):
            catalog.summarize(pd.DataFrame(), inputs=invalid)
    with pytest.raises(ValueError, match="unique"):
        _source(pd.DataFrame([[1, 2]], columns=["x", "x"]))
    with pytest.raises(ValueError):
        _source(pd.DataFrame({"fetched_at": ["bad"]}))
    with pytest.raises(TypeError, match="Unsupported result"):
        _source(pd.DataFrame({"value": [1, object()]}))
