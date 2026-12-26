"""JSON types and closed operation registry for declarative research plans."""

import inspect
from collections.abc import Callable, Mapping, Sequence
from datetime import date, datetime
from math import isfinite
from types import NoneType, UnionType
from typing import Union, get_args, get_origin

import pandas as pd
from jsonschema import Draft202012Validator, validators

from .. import catalog, data, research
from ..research.walk_forward import _DEFAULTS as _RULE_DEFAULTS
from ..research.walk_forward import _check_holdout

_DRAFT = "https://json-schema.org/draft/2020-12/schema"
_INPUTS = (pd.DataFrame, data.DataResult, research.ValidationResult, research.WalkForwardResult)
_PRIMITIVE = {
    str: "string",
    date: "string",
    datetime: "string",
    pd.Timestamp: "string",
    pd.Timedelta: "string",
    int: "integer",
    float: "number",
    bool: "boolean",
    NoneType: "null",
}
_POSITIVE = {
    "workers",
    "limit",
    "months",
    "annualization",
    "periods",
    "forward_horizon",
    "window",
    "funding_window",
    "min_universe",
}
_TWO_OR_MORE = {"min_pairs", "period", "train_sessions", "test_sessions", "execution_lag"}
_LONG_WINDOWS = {
    "research.market_monitor",
    "research.technical_indicators",
    "research.regime_performance",
    "research.signal_study",
}
_RUNNER_OPTIONS = {"cache", "cache_only", "refresh"}


def _registry():
    entries = {}
    for call, function in catalog._functions().items():
        result = inspect.signature(function, eval_str=True).return_annotation
        if call.startswith("data."):
            supported = result is data.DataResult
        else:
            supported = result is pd.DataFrame or result in catalog._TABLE_RESULTS
        if supported:
            entries[call] = function
    return entries


_OPERATIONS = _registry()


def operations() -> dict[str, Callable]:
    """Return the public queries and tabular research calls allowed in a plan."""
    return _OPERATIONS.copy()


def _parameters(call):
    if not isinstance(call, str) or call not in _OPERATIONS:
        raise ValueError("call must name a registered operation")
    return inspect.signature(_OPERATIONS[call], eval_str=True).parameters


def _variants(annotation):
    if get_origin(annotation) in (UnionType, Union):
        return get_args(annotation)
    return (annotation,)


def input_types(call: str) -> dict[str, tuple[type, ...]]:
    """Return each named reference input and the Python types it may consume."""
    inputs = {}
    for name, param in _parameters(call).items():
        variants = _variants(param.annotation)
        if all(t in _INPUTS for t in variants):
            inputs[name] = variants
    return inputs


def _object(properties, required):
    return {
        "type": "object",
        "properties": properties,
        "required": list(required),
        "additionalProperties": False,
    }


def _shape(annotation):
    if annotation in _PRIMITIVE:
        return {"type": _PRIMITIVE[annotation]}
    origin, args = get_origin(annotation), get_args(annotation)
    if origin in (UnionType, Union):
        choices = []
        for option in args:
            shape = _shape(option)
            if shape not in choices:
                choices.append(shape)
        return choices[0] if len(choices) == 1 else {"anyOf": choices}
    if origin is Mapping and args[0] is str:
        return {"type": "object", "additionalProperties": _shape(args[1])}
    if origin is tuple and args[-1] is not Ellipsis:
        return {
            "type": "array",
            "prefixItems": [_shape(t) for t in args],
            "minItems": len(args),
            "maxItems": len(args),
        }
    if origin in (tuple, list, Sequence):
        return {"type": "array", "items": _shape(args[0])}
    raise TypeError(f"No JSON task representation for {annotation}")


def _param(call, name, annotation):
    # These mappings carry additional structure beyond their type hints.
    if call == "data.ibkr_minutes" and name == "snapshot":
        fields = {
            "chart_step": {"const": 60},
            "source": {"const": "Last"},
            "time": _shape(list[str]),
            **{field: _shape(list[float]) for field in ("open", "high", "low", "close", "volume")},
        }
        optional = {key: _shape(str) for key in ("chart_start", "chart_end", "expires")}
        optional["delayed"] = _shape(int)
        return _object({**fields, **optional}, fields)
    if name == "market_cap":
        record = {key: {"type": "string"} for key in ("issuer_id", "period_end", "unit")}
        record["value"] = {"type": "number"}
        return {"type": ["array", "null"], "items": _object(record, record)}
    if name == "candidates":
        args = _parameters("research.validate_factor")
        rule = {
            key: _param("research.validate_factor", key, args[key].annotation)
            for key in ("score_col", *_RULE_DEFAULTS)
        }
        return {
            "type": "object",
            "minProperties": 1,
            "additionalProperties": _object(rule, ["score_col"]),
        }
    if call.startswith("data.") and name in {
        "instruments",
        "contracts",
        "series",
        "subjects",
        "issuer",
        "concepts",
    }:
        identifier = {"type": "string", "pattern": r"\S"}
        return {"anyOf": [identifier, {"type": "array", "items": identifier, "minItems": 1}]}
    prop = _shape(annotation)
    if name == "source" and call.startswith("data."):
        feeds = data.capabilities(dataset=call.removeprefix("data."))
        prop["enum"] = [feed["source"] for feed in feeds]
    if name in _POSITIVE:
        prop["minimum"] = 1
    if name in _TWO_OR_MORE or (name == "window" and call in _LONG_WINDOWS):
        prop["minimum"] = 2
    if name == "lag_weeks":
        prop["minimum"] = 0
    if name == "windows":
        prop.update(minItems=1, uniqueItems=True)
        prop["items"]["minimum"] = 2
    return prop


def _identifier():
    # Python's $ can match just before a final newline.
    return {"type": "string", "pattern": "^[A-Za-z][A-Za-z0-9_-]*$", "not": {"pattern": r"\s"}}


def _reference(types):
    properties = {"step": _identifier()}
    if pd.DataFrame not in types:
        return _object(properties, ["step"])
    properties["instruments"] = {
        "type": "array",
        "items": {"type": "string", "pattern": r"\S"},
        "minItems": 1,
        "uniqueItems": True,
    }
    single = _object(properties, ["step"])
    return {"oneOf": [single, {"type": "array", "items": single, "minItems": 2}]}


def _step(call):
    references = input_types(call)
    groups = {"params": {}, "inputs": {}}
    required = {"params": [], "inputs": []}
    for name, param in _parameters(call).items():
        if call == "data.bars" and name in _RUNNER_OPTIONS:
            continue
        group = "inputs" if name in references else "params"
        if group == "inputs":
            prop = _reference(references[name])
        else:
            prop = _param(call, name, param.annotation)
        default = param.default
        if default is inspect.Parameter.empty:
            required[group].append(name)
        else:
            prop["default"] = list(default) if isinstance(default, tuple) else default
        groups[group][name] = prop
    fields = {"id": _identifier(), "call": {"const": call}}
    for group, props in groups.items():
        fields[group] = _object(props, required[group])
    if call == "research.walk_forward":
        # Explicit null has the same meaning as an omitted optional argument.
        counts = ["train_sessions", "test_sessions"]
        fields["params"]["oneOf"] = [
            {
                "required": counts,
                "properties": {
                    **{key: {"type": "integer"} for key in counts},
                    "holdout": {"type": "null"},
                },
            },
            {
                "required": ["holdout"],
                "properties": {
                    **{key: {"type": "null"} for key in counts},
                    "holdout": {"type": "array"},
                },
            },
        ]
    return _object(fields, ["id", "call", *(k for k, v in required.items() if v)])


def schema(call: str | None = None) -> dict:
    """Return Draft 2020-12 JSON Schema for a complete version-1 plan or one call's step.

    This describes structure, not execution order, cross-step compatibility
    or data availability. Cache policy and paths are controlled by the runner.
    """
    if call is not None:
        return {"$schema": _DRAFT, **_step(call)}
    steps = {"type": "array", "minItems": 1, "items": {"oneOf": [_step(k) for k in _OPERATIONS]}}
    fields = {"version": {"type": "integer", "const": 1}, "steps": steps}
    return {"$schema": _DRAFT, **_object(fields, fields)}


# Standard JSON Schema allows integral floats for integer fields. Python APIs
# distinguish them and must also reject booleans as numbers.
_TYPES = Draft202012Validator.TYPE_CHECKER.redefine_many(
    {
        "integer": lambda _, x: type(x) is int,
        "number": lambda _, x: type(x) is int or (type(x) is float and isfinite(x)),
    }
)
_Validator = validators.extend(Draft202012Validator, type_checker=_TYPES)


def _error_path(error):
    while error.context:
        error = max(error.context, key=lambda e: (len(e.absolute_path), e.validator != "type"))
    path = list(error.absolute_path)
    if error.validator == "required":
        name = next(k for k in error.validator_value if k not in error.instance)
        path.append(name)
        nested = error.schema["properties"][name].get("required")
        if nested:
            path.append(nested[0])
    elif error.validator == "additionalProperties":
        path.append(next(k for k in error.instance if k not in error.schema["properties"]))
    label = "".join(f"[{key}]" if isinstance(key, int) else f".{key}" for key in path)
    reason = {
        "required": "is required",
        "additionalProperties": "is not allowed",
        "minimum": f"must be at least {error.validator_value}",
        "uniqueItems": "must not contain duplicates",
        "type": "has an invalid JSON type",
    }.get(error.validator, f"failed the {error.validator} constraint")
    return f"{label.lstrip('.') or 'step'} {reason}"


def check_step(step: dict) -> None:
    """Validate one step without executing it or exposing supplied values in errors."""
    if not isinstance(step, dict):
        raise ValueError("step must be an object")
    if not isinstance(step.get("call"), str):
        raise ValueError("call must name a registered operation")
    problem = next(_Validator(schema(step["call"])).iter_errors(step), None)
    if problem is not None:
        if problem.validator == "oneOf" and list(problem.path) == ["params"]:
            raise ValueError("params requires either holdout or train_sessions and test_sessions")
        raise ValueError(_error_path(problem))
    if step["call"] == "research.walk_forward":
        params = step["params"]
        if params.get("holdout") is not None:
            _check_holdout(params["holdout"])
        candidate = params.get("path_candidate")
        if candidate is not None and candidate not in params["candidates"]:
            raise ValueError("params.path_candidate must name a declared candidate")
