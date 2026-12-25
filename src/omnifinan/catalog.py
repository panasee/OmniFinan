"""Offline discovery and bounded JSON previews for external research tools."""

import hashlib
import inspect
import json
from dataclasses import fields, is_dataclass
from datetime import date
from math import isfinite, isinf, isnan

import numpy as np
import pandas as pd

from . import data, research

__all__ = ["describe", "summarize"]

_TABLE_RESULTS = (
    research.MonitorResult,
    research.ValidationResult,
    research.WalkForwardResult,
    research.SignalStudyResult,
    research.RegimeResult,
)


def _functions():
    """Expose the same set of public functions to discovery and task selection."""
    return {
        f"{prefix}.{key}": getattr(module, key)
        for prefix, module in (("data", data), ("research", research))
        for key in module.__all__
        if inspect.isfunction(getattr(module, key))
    }


def _json(value):
    """Convert result values without stringifying unknown objects or non-string keys."""
    if type(value) in (str, int, bool) or (type(value) is float and isfinite(value)):
        return value
    if isinstance(value, np.datetime64):
        value = pd.Timestamp(value)
    elif isinstance(value, np.generic):
        value = value.item()
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, dict):
        if not all(isinstance(key, str) for key in value):
            raise TypeError("Expected string keys in result metadata")
        return {key: _json(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json(item) for item in value]
    if isinstance(value, (date, pd.Timedelta)):
        value = value.isoformat()
    elif isinstance(value, float):
        if isnan(value):
            value = None
        elif isinf(value):
            value = "Infinity" if value > 0 else "-Infinity"
    elif not isinstance(value, (str, int, bool)):
        raise TypeError(f"Unsupported result value: {type(value).__name__}")
    return value


def _annotation(annotation):
    if annotation is inspect.Signature.empty:
        return None
    return annotation if isinstance(annotation, str) else inspect.formatannotation(annotation)


def _describe(name, function):
    signature = inspect.signature(function)
    parameters = {}
    for key, arg in signature.parameters.items():
        spec = {"kind": arg.kind.name, "type": _annotation(arg.annotation)}
        spec["required"] = arg.default is inspect.Parameter.empty
        if not spec["required"]:
            spec["default"] = _json(arg.default)
        parameters[key] = spec
    result = inspect.get_annotations(function, eval_str=True).get("return")
    purpose = inspect.getdoc(function)
    if not purpose:
        raise ValueError(f"Missing public docstring for {name}")
    summary, _, notes = purpose.partition("\n\n")
    entry = {
        "name": name,
        "summary": summary.replace("\n", " "),
        "notes": notes,
        "signature": str(signature),
        "parameters": parameters,
        "returns": _annotation(signature.return_annotation),
        "result_fields": [field.name for field in fields(result)] if is_dataclass(result) else [],
        "sources": _json(data.capabilities(dataset=function.__name__))
        if result is data.DataResult
        else [],
    }
    if result in (data.DataResult, pd.DataFrame):
        entry["result_hint"] = "catalog.summarize(result, limit=0)['tables']['frame']['columns']"
    return entry


def describe(name: str | None = None) -> dict:
    """Describe one public function (e.g. 'data.bars') or all exported query/research functions.

    Read notes for time boundaries, required history and interpretation limits.
    Source conditions describe implementation support only. Use summarize(result,
    limit=0) for the exact columns, including dynamic names such as ret_20.
    """
    functions = _functions()
    if name is None:
        return {key: _describe(key, function) for key, function in functions.items()}
    if name not in functions:
        raise ValueError(f"Unknown public function {name!r}. Use describe() to list names.")
    return _describe(name, functions[name])


def _check_columns(frame: pd.DataFrame) -> None:
    if not frame.columns.is_unique or not all(isinstance(c, str) for c in frame.columns):
        raise ValueError("Expected unique string column names for a JSON preview")


def _table(frame: pd.DataFrame, limit: int) -> dict:
    _check_columns(frame)
    sample = frame.head(limit)
    # Keep session dates, validation segment labels and other non-default row keys.
    index_columns = []
    if frame.index.name is not None or not frame.index.equals(pd.RangeIndex(len(frame))):
        for i, label in enumerate(frame.index.names):
            name = str(label) if label is not None else f"index_{i}"
            while name in frame.columns or name in index_columns:
                name = "_" + name
            index_columns.append(name)
        sample = sample.reset_index(names=index_columns)

    missing = frame.isna().sum()
    infinite = frame.isin([np.inf, -np.inf]).sum()
    diagnostics = {}
    for column in frame:
        if column in {"status", "reason"} or column.endswith("_reason"):
            reasons = frame[column].dropna()
            diagnostics[column] = reasons[reasons != ""].value_counts().to_dict()
        elif column == "issues":
            diagnostics["rows_with_issues"] = int(frame[column].dropna().map(bool).sum())
        elif column in {"warmup", "undefined"}:
            diagnostics[column] = frame[column].explode().value_counts().to_dict()
    return _json(
        {
            "rows": len(frame),
            "columns": frame.columns.tolist(),
            "index_columns": index_columns,
            "missing": missing[missing > 0].to_dict(),
            "nonfinite": infinite[infinite > 0].to_dict(),
            "diagnostics": diagnostics,
            "truncated": len(frame) > limit,
            "preview": sample.to_dict("records"),
        }
    )


def _metadata(result: data.DataResult) -> dict:
    try:
        result.require_complete()
    except data.IncompleteData:
        complete = False
    else:
        complete = True
    return {
        "complete": complete,
        "meta": _json(result.meta),
        "coverage": _json(result.coverage),
        "issues": _json(result.issues),
    }


def _source(result: data.DataResult) -> dict:
    if not isinstance(result, data.DataResult):
        raise TypeError("Each entry in inputs must be a DataResult")
    frame = result.frame
    _check_columns(frame)
    first = last = None
    if "fetched_at" in frame:
        times = pd.to_datetime(frame["fetched_at"], utc=True, format="ISO8601")
        first, last = _json(times.min()), _json(times.max())

    # Cache round trips can reorder fields. Stream rows in their original order.
    columns = sorted(c for c in frame if c != "fetched_at")
    encode = json.JSONEncoder(sort_keys=True, separators=(",", ":"), allow_nan=False).encode
    digest = hashlib.sha256(encode([len(frame), columns]).encode())
    for row in zip(*(frame[c] for c in columns), strict=True):
        digest.update(b"\n")
        digest.update(encode(_json(row)).encode())
    return {
        **_metadata(result),
        "rows": len(frame),
        "fetched_at_min": first,
        "fetched_at_max": last,
        "sha256": digest.hexdigest(),
    }


def _parameter(value):
    """Copy only plain JSON data. Never stringify paths, callables or arbitrary objects."""
    if type(value) is dict and all(type(k) is str for k in value):
        return {k: _parameter(v) for k, v in value.items()}
    if type(value) is list:
        return [_parameter(v) for v in value]
    if type(value) is float and not isfinite(value):
        raise ValueError("Numbers in parameters must be finite")
    if value is None or type(value) in (bool, int, float, str):
        return value
    raise TypeError("parameters must contain only plain JSON values with string keys")


def summarize(
    result: data.DataResult
    | pd.DataFrame
    | research.MonitorResult
    | research.ValidationResult
    | research.WalkForwardResult
    | research.SignalStudyResult
    | research.RegimeResult,
    *,
    limit: int = 5,
    inputs: dict[str, data.DataResult] | None = None,
    parameters: dict | None = None,
) -> dict:
    """Preview the first limit rows per table, in their original order.

    Missing and infinity counts cover entire columns, including rows outside the
    preview. Missing values become JSON null and infinities become signed strings.
    DataResult coverage and issues are always included, even with limit=0.

    Optional inputs and JSON parameters record caller declarations. They do not
    establish causality or guarantee gap-free history. Each input SHA-256 covers
    all normalized JSON rows in order, with sorted columns excluding fetched_at
    and the DataFrame index. Fetch bounds are UTC or null when unavailable.
    """
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
        raise ValueError("limit must be a nonnegative integer")
    out = {"type": type(result).__name__}
    if isinstance(result, data.DataResult):
        out.update(_metadata(result))
        tables = {"frame": result.frame}
    elif isinstance(result, pd.DataFrame):
        tables = {"frame": result}
    elif isinstance(result, _TABLE_RESULTS):
        tables = {field.name: getattr(result, field.name) for field in fields(result)}
    else:
        raise TypeError(f"Unsupported result type: {type(result).__name__}")
    out["tables"] = {name: _table(frame, limit) for name, frame in tables.items()}
    if inputs is not None or parameters is not None:
        provenance = {}
        if parameters is not None:
            if type(parameters) is not dict:
                raise TypeError("parameters must be a JSON object")
            provenance["parameters"] = _parameter(parameters)
        if inputs is not None:
            if not isinstance(inputs, dict) or not all(
                isinstance(key, str) and key.strip() for key in inputs
            ):
                raise TypeError("inputs must be a dict with nonempty string names")
            provenance["inputs"] = {name: _source(value) for name, value in inputs.items()}
        out["provenance"] = provenance
    return out
