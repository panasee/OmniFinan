"""Ordered JSON research plans. All I/O policy remains with the caller."""

import inspect
import json
import os
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .. import __version__, catalog, data
from ..data.health import _redact
from .spec import check_step, input_types, operations


@dataclass
class TaskResult:
    """Native outputs indexed by step ID, and a separate JSON evidence report."""

    results: dict[str, object]
    report: dict


def _safe(details):
    for name in ("FRED_API_KEY", "SEC_USER_AGENT"):
        if secret := os.getenv(name, "").strip():
            details = _redact(details, secret)
    return details


class TaskError(ValueError):
    """A rejected plan or failed operation, with machine-readable context."""

    def __init__(self, reason, *, step=None, call=None, error=None, step_index=None):
        if isinstance(error, data.DataError):
            details = error.as_dict()
        else:
            details = {
                "code": "invalid_plan" if error is None else "step_failed",
                "reason": reason,
                "hint": "Check tasks.schema(call), input references and catalog.describe(call).",
            }
        if step is not None:
            details.update(step=step, call=call)
        if step_index is not None:
            details["step_index"] = step_index
        self.details = _safe(details)
        label = f"{self.details['step']} ({call}): " if step is not None else ""
        super().__init__(label + self.details["reason"])

    def as_dict(self) -> dict:
        return self.details.copy()


def _arguments(params):
    if params.get("market_cap") is None:
        return params.copy()
    values = {}
    for row in params["market_cap"]:
        key = (row["issuer_id"], row["period_end"], row["unit"])
        if key in values:
            raise ValueError("Duplicate params.market_cap issuer, period and unit")
        values[key] = row["value"]
    return {**params, "market_cap": values}


def _refs(value):
    return value if isinstance(value, list) else [value]


def _prepare(plan):
    try:
        plan = catalog._parameter(plan)
    except (TypeError, ValueError) as exc:
        raise TaskError(str(exc)) from exc
    if not isinstance(plan, dict) or plan.keys() != {"version", "steps"}:
        raise TaskError("Expected a plan containing only version and steps")
    if type(plan["version"]) is not int or plan["version"] != 1:
        raise TaskError("Expected integer version 1")
    if not isinstance(plan["steps"], list) or not plan["steps"]:
        raise TaskError("steps must be a nonempty array")

    registry = operations()
    outputs = {}
    for i, step in enumerate(plan["steps"]):
        try:
            check_step(step)
        except ValueError as exc:
            raise TaskError(f"steps[{i}]: {exc}", step_index=i) from exc
        key, call = step["id"], step["call"]
        try:
            if key in outputs:
                raise ValueError("Duplicate step id")
            _arguments(step.get("params", {}))
            types = input_types(call)
            for name, value in step.get("inputs", {}).items():
                for ref in _refs(value):
                    output = outputs.get(ref["step"])
                    if output is None:
                        raise ValueError(f"inputs.{name} must refer to a previous step")
                    if output not in types[name] and not (
                        output is data.DataResult and pd.DataFrame in types[name]
                    ):
                        raise ValueError(f"Incompatible result type for inputs.{name}")
            outputs[key] = inspect.signature(registry[call], eval_str=True).return_annotation
        except ValueError as exc:
            raise TaskError(str(exc), step=key, call=call, step_index=i) from exc
    return plan["steps"]


def validate(plan: dict) -> list[str]:
    """Check JSON, signatures, order and input types offline. Return ordered step IDs.

    Provider-specific restrictions, table columns and actual coverage are
    checked by the underlying operations at run time.
    """
    return [step["id"] for step in _prepare(plan)]


def _frame(result, ref):
    if isinstance(result, data.DataResult):
        # A published FRED null is an observation, not a failed series. It
        # reaches this point only after the caller opted into allow_partial.
        if not (
            result.meta["dataset"] == "macro"
            and result.coverage
            and all(
                row["complete"] or row.get("null_observations") for row in result.coverage.values()
            )
            and all(issue["code"] == "incomplete" for issue in result.issues)
        ):
            result.require_complete()
        result = result.frame
    if "instruments" in ref:
        wanted = ref["instruments"]
        if "instrument_id" not in result or not set(wanted) <= set(result["instrument_id"]):
            raise ValueError(f"Requested instruments absent from {ref['step']}")
        result = result.loc[result.instrument_id.isin(wanted)].copy()
    return result


def _input(results, value, expected, call):
    if pd.DataFrame not in expected:
        return results[value["step"]]
    frames = [_frame(results[ref["step"]], ref) for ref in _refs(value)]
    if len(frames) == 1:
        return frames[0]
    if call == "research.lead_lag":
        # Yahoo and Binance expose different trade and volume fields. Compare
        # only the close and its full timing, basis and market metadata.
        fields = [
            "instrument_id",
            "source",
            "interval",
            "price_basis",
            "currency",
            "bar_start",
            "bar_end",
            "close",
            "is_final",
        ]
        frames = [f[fields] for f in frames]
    if any(set(f.columns) != set(frames[0].columns) for f in frames[1:]):
        raise ValueError("Combined tables must have the same columns")
    return pd.concat(frames, ignore_index=True)


def _evidence(result):
    source = catalog._source(result)
    if result.meta["dataset"] == "macro":
        # The provider can omit an edge date entirely. Record returned dates
        # separately from the requested window and explicit null counts.
        for name, rows in result.frame.groupby("series_id", observed=True):
            dates = rows["observation_date"]
            source["coverage"][name].update(
                first_observation=str(dates.min()), last_observation=str(dates.max())
            )
    return _safe(source)


def _quality(summary, evidence):
    for name, table in summary["tables"].items():
        if not table["rows"]:
            yield dict(code="empty_table", table=name, count=1)
        for metric in ("missing", "nonfinite"):
            if columns := table[metric]:
                yield dict(
                    code=f"{metric}_cells", table=name, count=sum(columns.values()), columns=columns
                )
        if count := table["diagnostics"].get("rows_with_issues"):
            yield dict(code="rows_with_issues", table=name, count=count)
    for key, source in evidence.items():
        if not source["complete"]:
            yield dict(code="incomplete_source", table=key, count=len(source["issues"]))
        if source["meta"].get("source") == "fred_csv":
            yield dict(code="unversioned_macro", table=key, count=len(source["coverage"]))
        if source["meta"].get("scope") == "latest_snapshot":
            yield dict(code="snapshot_only", table=key, count=1)


def _check_policy(steps, cache, cache_only, limit):
    if type(limit) is not int or limit < 0:
        raise TaskError("limit must be a nonnegative integer")
    if type(cache_only) is not bool:
        raise TaskError("cache_only must be boolean")
    if cache_only:
        if not cache:
            raise TaskError("cache_only requires a cache")
        for step in steps:
            call = step["call"]
            if call.startswith("data.") and call != "data.bars":
                raise TaskError(
                    "cache_only supports only data.bars queries", step=step["id"], call=call
                )


def run(
    plan: dict, *, cache: Path | str | bool | None = None, cache_only: bool = False, limit: int = 5
) -> TaskResult:
    """Run a validated batch in order, once per distinct data call and parameters.

    Identical queries share a native DataResult. Treat native results as read-only.
    limit bounds only the per-table previews. Offline mode permits only bars and
    local computations. No research step automatically fetches missing inputs.
    """
    steps = _prepare(plan)
    _check_policy(steps, cache, cache_only, limit)

    registry = operations()
    results, records, sources, seen = {}, {}, {}, {}
    for step in steps:
        key, call = step["id"], step["call"]
        params, inputs = step.get("params", {}), step.get("inputs", {})
        record = {"call": call, "params": params, "inputs": inputs}
        try:
            if call.startswith("data."):
                query = (call, json.dumps(params, sort_keys=True))
                if query in seen:
                    origin = record["reused_from"] = seen[query]
                    result = results[origin]
                    summary = records[origin]["summary"]
                else:
                    origin = seen[query] = key
                    options = (
                        dict(cache=cache, cache_only=cache_only) if call == "data.bars" else {}
                    )
                    result = registry[call](**params, **options)
                    sources[key] = _evidence(result)
                    summary = _safe(catalog.summarize(result, limit=limit))
                evidence = {origin: sources[origin]}
            else:
                types = input_types(call)
                args = {
                    name: _input(results, value, types[name], call)
                    for name, value in inputs.items()
                }
                result = registry[call](**args, **_arguments(params))
                summary = catalog.summarize(result, limit=limit)
                evidence = {
                    name: sources[name]
                    for value in inputs.values()
                    for ref in _refs(value)
                    for name in records[ref["step"]]["sources"]
                }
        except data.DataError as exc:
            # Provider exception chains can contain credential-bearing request URLs.
            # Keep the structured source error and show only the redacted context.
            raise TaskError(str(exc), step=key, call=call, error=exc) from None
        except (ValueError, TypeError, KeyError) as exc:
            raise TaskError(str(exc), step=key, call=call, error=exc) from exc
        results[key] = result
        record.update(
            sources=list(evidence), summary=summary, quality=list(_quality(summary, evidence))
        )
        records[key] = record

    return TaskResult(
        results, dict(version=1, library_version=__version__, steps=records, sources=sources)
    )
