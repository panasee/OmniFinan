"""Public task signatures, portable JSON Schema and strict Python numeric checks."""

import inspect
import json
import re

import pandas as pd
import pytest
from jsonschema import Draft202012Validator

from omnifinan import data, research
from omnifinan.tasks.spec import check_step, input_types, operations, schema

_PRICES = {
    "id": "prices",
    "call": "data.bars",
    "params": {
        "source": "yahoo",
        "instruments": ["US:STOCK:AAPL", "US:STOCK:MSFT"],
        "start": "2024-01-01",
        "end": "2024-04-01",
    },
}
_TABLE = {"step": "prices"}
_RETURNS = {"id": "signal_1", "call": "research.returns", "inputs": {"bars": _TABLE}}


def _reject(step, path):
    with pytest.raises(ValueError, match=re.escape(path)) as error:
        check_step(step)
    assert "hidden-secret" not in str(error.value)


def test_registry_and_closed_schemas_follow_exported_signatures():
    registry = operations()
    assert {key for key in registry if key.startswith("data.")} == {
        "data.actions",
        "data.bars",
        "data.facts",
        "data.filings",
        "data.funding",
        "data.headlines",
        "data.ibkr_minutes",
        "data.macro",
        "data.open_interest",
        "data.trades",
    }
    assert registry["research.composite_factor"] is research.composite_factor
    for name in ("parse_pdf_report", "rank", "apply_factor", "valuation_signal"):
        with pytest.raises(ValueError, match="call"):
            schema(f"research.{name}")
    for call, function in registry.items():
        fields = schema(call)["properties"]
        params, inputs = fields["params"], fields["inputs"]
        assert not params["additionalProperties"] and not inputs["additionalProperties"]
        expected = set(inspect.signature(function).parameters)
        if call == "data.bars":
            expected -= {"cache", "cache_only", "refresh"}
        assert set(params["properties"]) | set(inputs["properties"]) == expected
        assert set(inputs["properties"]) == set(input_types(call))
        if "source" in params["properties"]:
            actual = params["properties"]["source"]["enum"]
            assert actual == [d["source"] for d in data.capabilities(dataset=function.__name__)]
    assert input_types("research.macro_at_open") == {
        "bars": (pd.DataFrame,),
        "history": (data.DataResult,),
    }
    assert input_types("research.regime_performance")["study"] == (
        research.ValidationResult,
        research.WalkForwardResult,
    )


def test_draft_schema_is_portable_and_preserves_literal_defaults():
    spec = json.loads(json.dumps(schema(), allow_nan=False))
    Draft202012Validator.check_schema(spec)
    validator = Draft202012Validator(spec)
    plan = {"version": 1, "steps": [_PRICES, _RETURNS]}
    validator.validate(plan)
    assert not validator.is_valid({**plan, "unknown": False})
    assert not validator.is_valid({"version": 1, "steps": []})
    assert not validator.is_valid({**plan, "version": 2})
    for step in plan["steps"]:
        Draft202012Validator(schema(step["call"])).validate(step)
        assert check_step(step) is None
    defaults = schema("research.price_structure")["properties"]["params"]["properties"]
    assert defaults["windows"]["default"] == [5, 20, 60]


@pytest.mark.parametrize("key", ["cache", "cache_only", "refresh", "file_path"])
def test_runner_options_and_unknown_fields_are_not_json_parameters(key):
    _reject({**_PRICES, "params": {**_PRICES["params"], key: "hidden-secret"}}, f"params.{key}")


def test_missing_fields_unknown_calls_and_misplaced_inputs_have_safe_errors():
    _reject({**_RETURNS, "id": "not-an-id\n"}, "id")
    _reject({**_RETURNS, "id": "3bad"}, "id")
    _reject({**_RETURNS, "filename": "hidden-secret"}, "filename")
    _reject({"call": "hidden-secret", "id": "x"}, "call")
    _reject({"id": "x", "call": "data.bars"}, "params.instruments")
    _reject({"id": "x", "call": "research.returns"}, "inputs.bars")
    _reject({**_RETURNS, "params": {"bars": "hidden-secret"}}, "params.bars")
    _reject(
        {**_PRICES, "params": {**_PRICES["params"], "source": "hidden-secret"}}, "params.source"
    )


@pytest.mark.parametrize("bad", [True, 1.0, 0, -1, "hidden-secret"])
def test_strict_integer_and_lower_bounds(bad):
    _reject({**_PRICES, "params": {**_PRICES["params"], "workers": bad}}, "params.workers")
    _reject({**_RETURNS, "params": {"periods": bad}}, "params.periods")


def test_only_table_inputs_allow_filtering_and_concatenation():
    selected = {"step": "prices", "instruments": ["US:STOCK:AAPL"]}
    check_step({**_RETURNS, "inputs": {"bars": [selected, {"step": "more"}]}})
    _reject({**_RETURNS, "inputs": {"bars": [selected]}}, "inputs.bars")
    for bad in ([], ["A", "A"], [" "], ["A", False]):
        entry = {"step": "more", "instruments": bad}
        _reject({**_RETURNS, "inputs": {"bars": [selected, entry]}}, "inputs.bars[1].instruments")
    macro = {"call": "research.macro_at_open", "id": "aligned"}
    _reject(
        {**macro, "inputs": {"bars": selected, "history": selected}}, "inputs.history.instruments"
    )
    regime = {"id": "r", "call": "research.regime_performance", "params": {"vol_threshold": 0.2}}
    _reject(
        {**regime, "inputs": {"reference": selected, "study": [_TABLE, _TABLE]}}, "inputs.study"
    )


def test_walk_forward_window_modes_and_path_are_checked_before_execution():
    walk = {**_RETURNS, "call": "research.walk_forward"}
    params = {
        "candidates": {"value": {"score_col": "ret_5"}},
        "holdout": ["2024-01-01", "2025-01-01"],
        "path_candidate": "value",
    }
    check_step({**walk, "params": params})
    _reject({**walk, "params": {**params, "train_sessions": 20}}, "params")
    _reject({**walk, "params": {**params, "holdout": None}}, "params")
    _reject({**walk, "params": {**params, "path_candidate": "hidden-secret"}}, "path_candidate")
    _reject({**walk, "params": {**params, "holdout": ["hidden-secret", "2024-01-01"]}}, "holdout")
    _reject({**walk, "params": {**params, "holdout": params["holdout"][::-1]}}, "holdout")
    single = Draft202012Validator(schema("research.walk_forward"))
    assert single.is_valid({**walk, "params": params})
    assert not single.is_valid({**walk, "params": {**params, "test_sessions": 1}})
    assert not single.is_valid({**walk, "params": {**params, "train_sessions": 30}})


def test_liquidity_lag_is_optional_and_nonnegative():
    step = {
        "id": "paired",
        "call": "research.liquidity_comparison",
        "inputs": {"liquidity": {"step": "weekly"}, "bars": _TABLE},
    }
    check_step(step)
    check_step({**step, "params": {"lag_weeks": 4}})
    _reject({**step, "params": {"lag_weeks": -1}}, "params.lag_weeks")
    _reject({**step, "params": {"lag_weeks": False}}, "params.lag_weeks")


def test_nested_values_market_cap_and_candidate_types():
    flows = {
        "id": "quality",
        "call": "research.earnings_trends",
        "inputs": {"flows": {"step": "q"}},
    }
    cap = {"issuer_id": "0000320193", "period_end": "2024-03-30", "unit": "USD", "value": 100}
    check_step({**flows, "params": {"market_cap": [cap]}})
    _reject(
        {**flows, "params": {"market_cap": [{**cap, "value": True}]}}, "params.market_cap[0].value"
    )
    monitor = {**_RETURNS, "call": "research.market_monitor"}
    check_step({**monitor, "params": {"thresholds": {"ret_1": [">=", 0.2]}}})
    _reject(
        {**monitor, "params": {"thresholds": {"ret_1": [">=", False]}}},
        "params.thresholds.ret_1[1]",
    )
    walk = {**_RETURNS, "call": "research.walk_forward"}
    options = {"train_sessions": 50, "test_sessions": 20}
    rule = {"score_col": "ret_5", "long_short": True, "min_universe": 2}
    check_step({**walk, "params": {**options, "candidates": {"a": rule}}})
    bad = {**rule, "min_universe": 2.0}
    _reject(
        {**walk, "params": {**options, "candidates": {"a": bad}}},
        "params.candidates.a.min_universe",
    )
