"""End-to-end contracts for batch preflight, execution and evidence."""

import json
import traceback
from copy import deepcopy

import pandas as pd
import pytest

from omnifinan import __version__, catalog, data, research, tasks
from omnifinan.data import queries
from omnifinan.data.providers import binance, us_market
from omnifinan.tasks.__main__ import main

A, B = "US:STOCK:AAPL", "US:STOCK:MSFT"
PRICES = {
    "id": "prices",
    "call": "data.bars",
    "params": dict(instruments=[A, B], source="yahoo", start="2024-07-01", end="2024-07-06"),
}
RETURNS = {
    "id": "changes",
    "call": "research.returns",
    "inputs": {"bars": {"step": "prices", "instruments": [B]}},
    "params": {"periods": 1},
}
RATES = {
    "id": "rates",
    "call": "data.macro",
    "params": dict(
        series="FRED:DGS10",
        start="2024-07-03",
        end="2024-07-06",
        source="fred_csv",
        allow_partial=True,
    ),
}


def _plan(*steps):
    return {"version": 1, "steps": deepcopy(list(steps))}


@pytest.fixture
def requests(monkeypatch):
    calls = []

    def history(symbol, q):
        calls.append(symbol)
        prices = [10, 11, 12, 14] if symbol == "AAPL" else [5, 5, 6, 7]
        return pd.DataFrame(
            dict(Open=prices, High=prices, Low=prices, Close=prices, Volume=[10] * 4),
            index=pd.DatetimeIndex(
                ["2024-07-01", "2024-07-02", "2024-07-03", "2024-07-05"], tz="America/New_York"
            ),
        )

    monkeypatch.setattr(us_market, "_history", history)
    return calls


@pytest.mark.parametrize(
    "bad",
    [
        {},
        {"steps": [], "version": 1},
        {**_plan(PRICES), "version": True},
        {**_plan(PRICES), "path": "wrong"},
        _plan(PRICES, PRICES),
        _plan(RETURNS, PRICES),
        _plan(PRICES, {**RETURNS, "params": {"periods": True}}),
        _plan(PRICES, {**RETURNS, "params": {"periods": float("nan")}}),
        _plan(PRICES, {**RETURNS, "params": {"periods": object()}}),
        _plan(PRICES, {**RETURNS, "call": "research.__dict__"}),
        _plan(
            PRICES,
            {**PRICES, "id": "alias", "params": {**PRICES["params"], "cache": "inside-plan"}},
        ),
        _plan(
            PRICES,
            {
                "id": "regimes",
                "call": "research.regime_performance",
                "inputs": {"study": {"step": "prices"}, "reference": {"step": "prices"}},
                "params": {"vol_threshold": 0.15},
            },
        ),
    ],
)
def test_preflight_before_providers(requests, bad):
    with pytest.raises(tasks.TaskError) as error:
        tasks.run(bad)
    assert error.value.as_dict()["code"] == "invalid_plan"
    assert not requests


def test_branching_reuse_and_full_evidence(requests, tmp_path):
    duplicate = {**PRICES, "id": "again", "params": dict(reversed(PRICES["params"].items()))}
    rank = {
        "id": "rank",
        "call": "research.relative_strength",
        "inputs": {"bars": {"step": "again"}},
        "params": {"benchmark": A, "periods": 2},
    }
    plan = _plan(PRICES, RETURNS, duplicate, rank)
    assert tasks.validate(plan) == ["prices", "changes", "again", "rank"]
    assert requests == []
    job = tasks.run(plan, limit=0, cache=tmp_path)
    assert requests == ["AAPL", "MSFT"]
    history = job.results["prices"]
    assert history is job.results["again"]
    pd.testing.assert_frame_equal(
        job.results["changes"],
        research.returns(history.frame.loc[history.frame.instrument_id == B], 1),
    )
    pd.testing.assert_frame_equal(
        job.results["rank"], research.relative_strength(history.frame, A, 2)
    )
    steps = job.report["steps"]
    assert job.report["library_version"] == __version__
    assert list(job.report["sources"]) == ["prices"]
    assert (
        job.report["sources"]["prices"]
        == catalog.summarize(job.results["changes"], inputs={"prices": history})["provenance"][
            "inputs"
        ]["prices"]
    )
    assert steps["again"]["reused_from"] == "prices"
    assert steps["rank"]["sources"] == ["prices"]
    table = steps["changes"]["summary"]["tables"]["frame"]
    assert (
        table["preview"] == []
        and table["truncated"]
        and table["rows"] == len(job.results["changes"])
    )
    assert steps["changes"]["quality"] == [
        dict(code="missing_cells", table="frame", count=1, columns={"ret_1": 1})
    ]
    assert json.loads(json.dumps(job.report, allow_nan=False)) == job.report
    offline = tasks.run(plan, cache=tmp_path, cache_only=True)
    assert requests == ["AAPL", "MSFT"]
    assert (
        job.report["sources"]["prices"]["sha256"] == offline.report["sources"]["prices"]["sha256"]
    )
    plan["steps"][1]["inputs"]["bars"]["instruments"].clear()
    assert steps["changes"]["inputs"]["bars"]["instruments"] == [B]
    chart = dict(step="changes", table="frame", x="bar_end", y="ret_1")
    assert "<svg" in tasks.render_html(job, charts=[chart])


def test_two_sources_with_different_columns(requests, monkeypatch):
    def crypto(q, url, params, key, *, step_ms):
        times = pd.date_range(q.start, q.end, freq="h", inclusive="left")
        for price, time in enumerate(times, 100):
            start = int(time.timestamp() * 1000)
            yield [start, price, price, price, price, 1, start + step_ms - 1, price, 2, 0, 0, 0]

    monkeypatch.setattr(binance, "_rows", crypto)
    btc = {
        "id": "btc",
        "call": "data.bars",
        "params": dict(
            instruments="BINANCE:SPOT:BTC/USDT",
            source="binance",
            interval="1h",
            start="2024-07-01",
            end="2024-07-06",
        ),
    }
    moves = {
        "id": "moves",
        "call": "research.lead_lag",
        "params": {"reference": A, "alignment": "us_close", "lags": [0]},
        "inputs": {"bars": [{"step": "prices", "instruments": [A]}, {"step": "btc"}]},
    }
    job = tasks.run(_plan(PRICES, btc, moves))
    assert job.report["steps"]["moves"]["sources"] == ["prices", "btc"]
    assert job.results["moves"]["n_pairs"].tolist() == [3]
    assert "trade_count" in job.results["btc"].frame


def test_missing_member_and_offline_policy(requests, tmp_path):
    with pytest.raises(tasks.TaskError, match="cache_only supports"):
        tasks.run(_plan(PRICES, RATES), cache=tmp_path, cache_only=True)
    with pytest.raises(tasks.TaskError, match="requires a cache"):
        tasks.run(_plan(PRICES), cache_only=True)
    with pytest.raises(tasks.TaskError) as err:
        tasks.run(_plan(PRICES), cache=tmp_path, cache_only=True)
    assert err.value.as_dict()["code"] == "cache_miss"
    assert not requests
    bad = _plan(PRICES, RETURNS)
    bad["steps"][1]["inputs"]["bars"]["instruments"].append("US:ETF:SPY")
    with pytest.raises(tasks.TaskError, match="absent") as err:
        tasks.run(bad)
    assert err.value.as_dict()["step"] == "changes"


def test_partial_batch_redacts_errors_and_stops_analysis(monkeypatch, requests):
    secret = "not-a-real-key"
    monkeypatch.setenv("FRED_API_KEY", secret)
    original = us_market._history

    def history(symbol, q):
        if symbol == "AAPL":
            raise data.DataError(f"rejected {secret}")
        return original(symbol, q)

    monkeypatch.setattr(us_market, "_history", history)
    partial = _plan(PRICES)
    partial["steps"][0]["params"]["allow_partial"] = True
    report = tasks.run(partial).report
    assert secret not in json.dumps(report)
    assert report["sources"]["prices"]["issues"][0]["code"] == "source_error"
    partial["steps"].append(RETURNS)
    with pytest.raises(tasks.TaskError) as error:
        tasks.run(partial)
    details = error.value.as_dict()
    assert details["code"] == "incomplete" and details["step"] == "changes"
    assert secret not in str(error.value) and secret not in json.dumps(details)


def test_published_nulls_keep_their_provenance(monkeypatch):
    def reader(q):
        return pd.DataFrame(
            dict(
                series_id=q.subject,
                observation_date=["2024-07-03", "2024-07-04", "2024-07-05"],
                vintage_date=None,
                vintage_end=None,
                value=[4.36, None, 4.28],
            )
        )

    monkeypatch.setitem(queries._READERS, ("fred_csv", "macro"), reader)
    step = {
        "id": "levels",
        "call": "research.macro_snapshot",
        "inputs": {"frame": {"step": "rates"}},
    }
    job = tasks.run(_plan(RATES, step))
    assert job.results["levels"]["value"].isna().sum() == 1
    assert not job.report["sources"]["rates"]["complete"]
    bounds = job.report["sources"]["rates"]["coverage"]["FRED:DGS10"]
    assert bounds["first_observation"] == "2024-07-03"
    assert bounds["last_observation"] == "2024-07-05"
    assert bounds["null_observations"] == 1
    assert "first_observation" not in job.results["rates"].coverage["FRED:DGS10"]
    assert any(i["code"] == "unversioned_macro" for i in job.report["steps"]["levels"]["quality"])
    assert {"code": "incomplete_source", "table": "rates", "count": 1} in job.report["steps"][
        "levels"
    ]["quality"]
    with pytest.raises(tasks.TaskError) as error:
        tasks.run(_plan(RATES, {**step, "params": {"as_of": "2024-07-04"}}))
    assert error.value.as_dict()["code"] == "step_failed"


def test_market_cap_keys_cannot_overwrite(requests):
    row = dict(issuer_id="0000320193", period_end="2024-03-30", unit="USD", value=10)
    step = {
        "id": "r",
        "call": "research.financial_ratios",
        "inputs": {"flows": {"step": "prices"}},
        "params": {"market_cap": [row, row]},
    }
    with pytest.raises(tasks.TaskError, match=r"Duplicate params\.market_cap"):
        tasks.run(_plan(PRICES, step))
    assert not requests


def test_cli(tmp_path, capsys, requests):
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps(_plan(PRICES)), encoding="utf-8-sig")
    assert main(["schema", "data.bars"]) == 0
    assert json.loads(capsys.readouterr().out) == tasks.schema("data.bars")
    assert main(["validate", str(plan)]) == 0
    assert json.loads(capsys.readouterr().out) == {"steps": ["prices"]}
    assert not requests
    assert main(["run", str(plan), "--limit", "0"]) == 0
    assert (
        json.loads(capsys.readouterr().out)["sources"]["prices"]["rows"]
        == len(PRICES["params"]["instruments"]) * 4
    )
    plan.write_text('{"steps":[],"steps":[]}', encoding="utf8")
    assert main(["validate", str(plan)]) == 1
    streams = capsys.readouterr()
    assert not streams.out and "Duplicate" in json.loads(streams.err)["reason"]


def test_cli_bad_arguments_are_machine_readable(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["run", "--limit", "bad"])
    streams = capsys.readouterr()
    assert exc.value.code != 0 and not streams.out
    assert json.loads(streams.err)["code"] == "invalid_arguments"


def test_task_error_does_not_expose_secrets_in_tracebacks(monkeypatch):
    secret = "private-secret"
    monkeypatch.setenv("SEC_USER_AGENT", secret)

    def history(symbol, q):
        raise data.DataError(f"provider rejected {secret}")

    monkeypatch.setattr(us_market, "_history", history)
    with pytest.raises(tasks.TaskError) as error:
        tasks.run(_plan(PRICES))
    assert secret not in "".join(traceback.format_exception(error.value))
    assert error.value.as_dict()["subject"] == A


def test_plan_rejects_empty_batch_before_any_provider_access(requests):
    bad = {**PRICES, "id": "empty", "params": {**PRICES["params"], "instruments": []}}
    with pytest.raises(tasks.TaskError) as issue:
        tasks.run(_plan(PRICES, bad))
    assert not requests
    assert issue.value.as_dict()["step_index"] == 1
    assert "instruments" in issue.value.as_dict()["reason"]
