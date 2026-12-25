"""Point-in-time arithmetic on raw, company-wide SEC US-GAAP monetary flows."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from math import isfinite

import pandas as pd

_REVENUE = ("Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueNet")
_OCF = "NetCashProvidedByUsedInOperatingActivities"
_CAPEX = "PaymentsToAcquirePropertyPlantAndEquipment"
_SUPPORTED = {*_REVENUE, "GrossProfit", "OperatingIncomeLoss", "NetIncomeLoss", _OCF, _CAPEX}
_GROUP = ["issuer_id", "unit", "taxonomy", "concept"]
_SPAN = [*_GROUP, "period_start", "period_end"]
_COLUMNS = [
    *_SPAN,
    "as_of",
    "quarter_value",
    "quarter_method",
    "quarter_available_at",
    "quarter_sources",
    "quarter_reason",
    "ttm_start",
    "ttm_value",
    "ttm_available_at",
    "ttm_sources",
    "ttm_reason",
]
_DAY = timedelta(days=1)
_QUARTER = range(80, 101)
_HALF_YEAR = range(160, 201)
_NINE_MONTHS = range(240, 301)
_YEAR = range(350, 381)
_QUARTERS_PER_YEAR = 4


def _cutoff(as_of):
    if (isinstance(as_of, date) and not isinstance(as_of, datetime)) or (
        isinstance(as_of, str) and len(as_of) == len("YYYY-MM-DD")
    ):
        day = date.fromisoformat(str(as_of))
        return pd.Timestamp(
            datetime.combine(day, datetime.max.time()), tz="America/New_York"
        ).tz_convert("UTC")
    stamp = pd.Timestamp(as_of)
    if pd.isna(stamp) or stamp.tz is None:
        raise ValueError("as_of must be a calendar date or timezone-aware instant")
    return stamp.tz_convert("UTC")


def _visible(facts, cutoff):
    times = pd.to_datetime(facts["available_at"], errors="raise")
    if not facts.empty and (times.dt.tz is None or times.isna().any()):
        raise ValueError("available_at requires timezone-aware SEC acceptance timestamps")
    if facts.empty:
        return facts
    data = facts.loc[times <= cutoff].copy()
    data["available_at"] = times.loc[times <= cutoff].dt.tz_convert("UTC")
    if data[[*_SPAN, "value", "accession"]].isna().any().any():
        raise ValueError("Expected identified flow facts with both period dates and a value")
    if not data["taxonomy"].eq("us-gaap").all() or not data["concept"].isin(_SUPPORTED).all():
        raise ValueError(f"Supported US-GAAP additive concepts: {sorted(_SUPPORTED)}")
    if data["dimensions"].notna().any() or not all(
        isinstance(unit, str) and re.fullmatch("[A-Z]{3}", unit) for unit in data["unit"]
    ):
        raise ValueError("Only company-wide currency flows are supported")
    if any(pd.api.types.is_bool(value) or not isfinite(value) for value in data["value"]):
        raise ValueError("Flow values must be finite numbers, excluding booleans")
    for field in ("period_start", "period_end"):
        data[field] = data[field].map(date.fromisoformat)
    if (data.period_end < data.period_start).any():
        raise ValueError("Flow period ends before it starts")
    data = data.sort_values(["available_at", "accession"])
    data = data.drop_duplicates([*_SPAN, "available_at", "value"])
    if data.duplicated([*_SPAN, "available_at"]).any():
        raise ValueError("Conflicting versions of the same flow at one acceptance time")
    # Keep every confirmation of the current value since its last change. A
    # repeated total can confirm a revised prefix, but a superseded value cannot.
    changed = data.value.ne(data.groupby(_SPAN).value.shift())
    data["_changed_at"] = data.available_at.where(changed)
    return data.loc[data.available_at >= data.groupby(_SPAN)["_changed_at"].transform("max")]


@dataclass(frozen=True)
class _Flow:
    start: date
    end: date
    value: float
    available: pd.Timestamp
    sources: tuple[str, ...]


def _sources(parts):
    return tuple(dict.fromkeys(s for part in parts for s in part.sources))


def _quarter(end, reported, history, previous):
    direct = [rows[0] for start, rows in reported.items() if (end - start).days + 1 in _QUARTER]
    if len(direct) > 1:
        return None, None, "ambiguous_quarter_dates"
    if direct:
        return direct[0], "reported", None

    candidates = []
    for start, totals in reported.items():
        days = (end - start).days + 1
        if days not in _HALF_YEAR and days not in _NINE_MONTHS and days not in _YEAR:
            continue
        # Exact common start, same issuer, currency and concept. Never subtract
        # two arbitrary consecutive statements (e.g. Q1 of the following year).
        for prefix in history.get(start, []):
            elapsed = (prefix.end - start).days + 1
            if (end - prefix.end).days in _QUARTER and (
                elapsed in _QUARTER or elapsed in _HALF_YEAR or elapsed in _NINE_MONTHS
            ):
                candidates.append((totals, [prefix], "cumulative_difference"))
        if days in _YEAR and not candidates and previous:
            quarters = _consecutive(previous, max(previous), _QUARTERS_PER_YEAR - 1)
            if (
                len(quarters) == _QUARTERS_PER_YEAR - 1
                and quarters[0].start == start
                and (end - quarters[-1].end).days in _QUARTER
            ):
                candidates.append((totals, quarters, "annual_minus_three_quarters"))
    if len(candidates) > 1:
        return None, None, "ambiguous_cumulative_period"
    if not candidates:
        return None, None, "missing_matching_prefix_or_unsupported_duration"
    totals, prior, method = candidates[0]
    # Use the earliest filing consistent with every component of this difference.
    threshold = max(p.available for p in prior)
    total = next((p for p in totals if p.available >= threshold), None)
    if total is None:
        return None, None, "prefix_revised_after_total"
    return (
        _Flow(
            prior[-1].end + _DAY,
            end,
            total.value - sum(p.value for p in prior),
            total.available,
            _sources([total, *prior]),
        ),
        method,
        None,
    )


def _consecutive(previous, end, count):
    parts = []
    while len(parts) < count and end in previous:
        row = previous[end]
        parts.append(row)
        end = row.start - _DAY
    return parts[::-1]


def quarterly_flows(facts: pd.DataFrame, *, as_of: str | date | datetime) -> pd.DataFrame:
    """Derive single-quarter and trailing twelve-month flows at one cutoff.

    Pass data.facts(period="all", versions="all").frame or an external
    DataFrame with one company-wide amount per filing, concept and span.
    Supply all ten columns listed below.
    - issuer_id (stable CIK string), accession (filing identifier).
    - taxonomy="us-gaap", concept (bare tag), dimensions=None.
    - unit (three uppercase currency letters), value (finite amount in
      currency units, with PP&E payments recorded as nonnegative outflows).
    - period_start and period_end (inclusive YYYY-MM-DD strings).
    - available_at (timezone-aware SEC acceptance timestamp, preferably UTC).

    Choose one revenue tag per series from Revenues, SalesRevenueNet or
    RevenueFromContractWithCustomerExcludingAssessedTax. Other supported
    tags are GrossProfit, OperatingIncomeLoss, NetIncomeLoss,
    NetCashProvidedByUsedInOperatingActivities and
    PaymentsToAcquirePropertyPlantAndEquipment.

    Include all revisions and confirmations. Recompute at each decision
    time. An as_of date includes the New York day. An aware instant includes
    acceptances at that instant. Reported quarters (80-100 inclusive days)
    take precedence over differences of cumulative facts with a common
    start. A revised prefix needs a total confirmed at or after the revision.
    TTM requires four adjacent quarters spanning 350-380 days. Inspect
    quarter_sources and ttm_sources for accessions and quarter_reason and
    ttm_reason for unavailable amounts.
    """
    cutoff = _cutoff(as_of)
    data = _visible(facts, cutoff)
    results = []
    for keys, group in data.groupby(_GROUP):
        previous, history = {}, {}
        for end, rows in group.groupby("period_end"):
            reported = {}
            for r in rows.itertuples():
                item = _Flow(r.period_start, end, r.value, r.available_at, (r.accession,))
                reported.setdefault(item.start, []).append(item)
            current, method, reason = _quarter(end, reported, history, previous)
            for start, confirmations in reported.items():
                history.setdefault(start, []).append(confirmations[0])
            if current:
                previous[end] = current
            parts = _consecutive(previous, end, _QUARTERS_PER_YEAR)
            complete = len(parts) == _QUARTERS_PER_YEAR and (end - parts[0].start).days + 1 in _YEAR
            results.append(
                {
                    **dict(zip(_GROUP, keys, strict=True)),
                    "period_start": current.start.isoformat() if current else None,
                    "period_end": end.isoformat(),
                    "as_of": cutoff,
                    "quarter_value": current.value if current else None,
                    "quarter_method": method,
                    "quarter_available_at": current.available if current else None,
                    "quarter_sources": current.sources if current else (),
                    "quarter_reason": reason,
                    "ttm_start": parts[0].start.isoformat() if complete else None,
                    "ttm_value": sum(p.value for p in parts) if complete else None,
                    "ttm_available_at": max(p.available for p in parts) if complete else None,
                    "ttm_sources": _sources(parts) if complete else (),
                    "ttm_reason": None if complete else reason or "need_four_contiguous_quarters",
                }
            )
    return pd.DataFrame(results, columns=_COLUMNS)


def _free_cash_flow(cash, capex, issues):
    if cash is None or capex is None:
        issues["free_cash_flow"] = "missing_operating_cash_or_capex"
    elif capex < 0:
        issues["free_cash_flow"] = "negative_capex_payments"
    else:
        return cash - capex
    return None


def financial_ratios(
    flows: pd.DataFrame,
    *,
    market_cap: Mapping[tuple[str, str, str], float] | None = None,
) -> pd.DataFrame:
    """Compute TTM ratios from quarterly_flows at one as_of.

    Supply market values known at that cutoff, keyed by (issuer_id,
    "YYYY-MM-DD" fiscal period end, currency). Use the same scale as the
    flows. No FX conversion is applied. Margins and yields are fractions.
    Enter PP&E payments as nonnegative outflows. Negative payments leave
    free cash flow unavailable with a reason in issues.
    """
    if flows.empty:
        raise ValueError("No visible flow records")
    if flows.as_of.nunique(dropna=False) != 1:
        raise ValueError("Do not mix as_of cutoffs in financial ratios")
    _check_flow_evidence(flows)
    results = []
    for (issuer, end, unit), group in flows.groupby(["issuer_id", "period_end", "unit"]):
        if group.concept.duplicated().any() or group.ttm_start.nunique() > 1:
            raise ValueError(f"Ambiguous concepts or mismatched TTM windows for {issuer} at {end}")
        cap = market_cap.get((issuer, end, unit)) if market_cap is not None else None
        if cap is not None and (isinstance(cap, bool) or not isfinite(cap) or cap <= 0):
            raise ValueError("Market cap must be finite and positive")
        inputs = {row.concept: row for row in group.itertuples() if pd.notna(row.ttm_value)}
        issues = {}
        revenue_tags = [name for name in _REVENUE if name in inputs]
        if len(revenue_tags) > 1:
            raise ValueError(f"Select one revenue concept for {issuer} at {end}")
        revenue = inputs[revenue_tags[0]].ttm_value if revenue_tags else None
        values = {name: row.ttm_value for name, row in inputs.items()}
        income = values.get("NetIncomeLoss")
        cash = values.get(_OCF)
        fcf = _free_cash_flow(cash, values.get(_CAPEX), issues)

        ratios = {}
        for name, numerator, denominator in (
            ("gross_margin", values.get("GrossProfit"), revenue),
            ("operating_margin", values.get("OperatingIncomeLoss"), revenue),
            ("net_margin", income, revenue),
            ("cash_conversion", cash, income),
            ("fcf_margin", fcf, revenue),
            ("pe", cap, income),
            ("ps", cap, revenue),
            ("fcf_yield", fcf, cap),
        ):
            ratios[name] = None
            if numerator is None or denominator is None:
                issues[name] = (
                    "missing_market_cap"
                    if name in {"pe", "ps", "fcf_yield"} and cap is None
                    else "missing_ttm_input"
                )
            elif denominator <= 0:
                issues[name] = "nonpositive_denominator"
            else:
                ratios[name] = numerator / denominator

        results.append(
            {
                "issuer_id": issuer,
                "period_end": end,
                "unit": unit,
                "as_of": group.as_of.iloc[0],
                "ttm_start": next(iter(inputs.values())).ttm_start if inputs else None,
                "market_cap": cap,
                "inputs": values,
                "sources": {name: row.ttm_sources for name, row in inputs.items()},
                "ttm_available_at": group.ttm_available_at.max(),
                "free_cash_flow": fcf,
                **ratios,
                "issues": issues,
            }
        )
    return pd.DataFrame(results)


@dataclass(frozen=True)
class _Quarter:
    start: date
    end: date
    inputs: dict[str, float]
    sources: dict[str, tuple[str, ...]]
    available_at: pd.Timestamp


def _check_flow_evidence(flows):
    cutoff = _cutoff(flows.as_of.iloc[0])
    for kind in ("quarter", "ttm"):
        values = flows[f"{kind}_value"].dropna()
        if values.empty:
            continue
        times = pd.to_datetime(flows.loc[flows[f"{kind}_value"].notna(), f"{kind}_available_at"])
        if times.dt.tz is None or times.isna().any() or (times > cutoff).any():
            raise ValueError(f"{kind} values require evidence available by as_of")
        if not values.map(isfinite).all():
            raise ValueError(f"Expected finite {kind} values")


def _trend_history(flows):
    history = {}
    visible = flows.loc[flows.quarter_value.notna()]
    for (issuer, unit, label), rows in visible.groupby(["issuer_id", "unit", "period_end"]):
        if rows.period_start.nunique(dropna=False) != 1:
            raise ValueError(f"Mismatched quarterly windows for {issuer} at {label}")
        if rows.concept.isin(_REVENUE).sum() > 1:
            raise ValueError(f"Select one revenue concept for {issuer} at {label}")
        start, end = date.fromisoformat(rows.period_start.iloc[0]), date.fromisoformat(label)
        if (end - start).days + 1 not in _QUARTER:
            raise ValueError("Expected 80-100 day quarterly flows")
        history.setdefault((issuer, unit), {})[end] = _Quarter(
            start,
            end,
            dict(zip(rows.concept, rows.quarter_value, strict=True)),
            dict(zip(rows.concept, rows.quarter_sources, strict=True)),
            rows.quarter_available_at.max(),
        )
    return history


def _quarter_measures(quarter, common):
    inputs = {key: quarter.inputs[key] for key in common} if quarter else {}
    issues = {}
    revenue = next((inputs[tag] for tag in _REVENUE if tag in inputs), None)
    income, cash = inputs.get("NetIncomeLoss"), inputs.get(_OCF)
    fcf = _free_cash_flow(cash, inputs.get(_CAPEX), issues)
    amounts = {
        "revenue": revenue,
        "operating_income": inputs.get("OperatingIncomeLoss"),
        "net_income": income,
        "operating_cash_flow": cash,
        "free_cash_flow": fcf,
    }
    ratios = {}
    for name, numerator, denominator in (
        ("net_margin", income, revenue),
        ("cash_conversion", cash, income),
        ("fcf_margin", fcf, revenue),
    ):
        ratios[name] = None
        if denominator is not None and denominator <= 0:
            issues[name] = "nonpositive_denominator"
        elif numerator is not None and denominator is not None:
            ratios[name] = numerator / denominator
    if fcf is None:
        issues["fcf_margin"] = issues["free_cash_flow"]
    return amounts, ratios, issues


def _quarter_changes(row, parts):
    current = parts[-1] if parts else None
    prior = None
    reason = None
    if len(parts) != _QUARTERS_PER_YEAR + 1:
        reason = "need_five_contiguous_quarters"
    elif (current.start - parts[0].start).days not in _YEAR or (
        current.end - parts[0].end
    ).days not in _YEAR:
        reason = "incomparable_fiscal_periods"
    else:
        prior = parts[0]

    for key, quarter in (("quarter", current), ("prior_quarter", prior)):
        row[f"{key}_start"] = quarter.start.isoformat() if quarter else None
        row[f"{key}_inputs"] = quarter.inputs.copy() if quarter else {}
        row[f"{key}_sources"] = quarter.sources.copy() if quarter else {}
    row["prior_period_end"] = prior.end.isoformat() if prior else None
    row["trend_available_at"] = max((q.available_at for q in (current, prior) if q), default=pd.NaT)
    if pd.notna(row["ttm_available_at"]):
        row["trend_available_at"] = max(row["ttm_available_at"], row["trend_available_at"])

    common = set(row["inputs"]).intersection(*(q.inputs for q in parts)) if prior else set()
    amounts, ratios, errors = _quarter_measures(current, common)
    bases, prior_ratios, prior_errors = _quarter_measures(prior, common)
    for name, value in (amounts | ratios).items():
        growth = name in amounts
        key = name + ("_yoy" if growth else "_yoy_change")
        base = bases[name] if growth else prior_ratios[name]
        row[key] = None
        if value is None or base is None:
            row["issues"][key] = (
                reason or errors.get(name) or prior_errors.get(name) or "missing_comparable_input"
            )
        elif growth and base <= 0:
            row["issues"][key] = "nonpositive_prior_quarter"
        else:
            row[key] = value / base - 1 if growth else value - base


def earnings_trends(
    flows: pd.DataFrame,
    *,
    market_cap: Mapping[tuple[str, str, str], float] | None = None,
) -> pd.DataFrame:
    """Compare same-quarter earnings and cash generation alongside TTM valuation.

    Pass the full output of quarterly_flows for one as_of. All results reflect
    versions visible at that cutoff. For historical decisions, recompute flows
    at each cutoff. trend_available_at is the latest SEC acceptance supporting
    the two quarter snapshots and current TTM, excluding external market values.

    The output keeps every financial_ratios field per issuer, fiscal period end
    and currency. Supply positive market values known by as_of, keyed by
    (issuer_id, "YYYY-MM-DD" period end, unit). price_to_fcf requires positive
    TTM free cash flow. A negative FCF yield remains a signed fraction.

    Comparison requires five adjacent 80-100 day quarters for each US-GAAP tag.
    Both starts and ends must be 350-380 days apart across the year, allowing
    52/53-week years without rescaling. This infers fiscal comparability from
    dates. Review fiscal calendar changes separately. Revenue tags never splice.

    *_yoy is current quarter / prior-year quarter minus one for positive bases.
    *_yoy_change subtracts the prior-year quarter's ratio from the current
    quarter's ratio. For margins, 0.01 is one percentage point. Cash conversion
    divides operating cash by positive net income. These comparisons use single
    quarters, while unqualified ratios use TTM inputs. Inspect quarter_inputs,
    prior_quarter_inputs, their source mappings and issues for missing measures.
    """
    ratios = financial_ratios(flows, market_cap=market_cap)
    history = _trend_history(flows)
    rows = ratios.to_dict("records")
    for row in rows:
        quarters = history.get((row["issuer_id"], row["unit"]), {})
        parts = _consecutive(
            quarters, date.fromisoformat(row["period_end"]), _QUARTERS_PER_YEAR + 1
        )
        _quarter_changes(row, parts)
        cap, fcf = row["market_cap"], row["free_cash_flow"]
        row["price_to_fcf"] = None
        if pd.isna(cap):
            row["issues"]["price_to_fcf"] = "missing_market_cap"
        elif pd.isna(fcf):
            row["issues"]["price_to_fcf"] = "missing_ttm_input"
        elif fcf <= 0:
            row["issues"]["price_to_fcf"] = "nonpositive_denominator"
        else:
            row["price_to_fcf"] = cap / fcf
    return pd.DataFrame(rows)
