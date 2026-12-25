import numpy as np
import pandas as pd
import pytest

from omnifinan import catalog
from omnifinan.research.financials import earnings_trends, financial_ratios, quarterly_flows

_AS_OF = "2025-03-01"
_PERIODS = [
    ("2024-01-01", "2024-03-31", "2024-04-20"),
    ("2024-04-01", "2024-06-30", "2024-07-20"),
    ("2024-07-01", "2024-09-30", "2024-10-20"),
    ("2024-10-01", "2024-12-31", "2025-01-20"),
]


def fact(n, value, *, ytd=False, concept="Revenues", issuer="0001"):
    start, end, accepted = _PERIODS[n - 1]
    return {
        "issuer_id": issuer,
        "taxonomy": "us-gaap",
        "concept": concept,
        "unit": "USD",
        "period_start": "2024-01-01" if ytd else start,
        "period_end": end,
        "value": value,
        "dimensions": None,
        "available_at": pd.Timestamp(accepted, tz="UTC"),
        "accession": f"{issuer}-{concept}-{n}",
    }


def test_ytd_and_year_end_are_differences_with_source_lineage():
    raw = pd.DataFrame([fact(n, n**2, ytd=True) for n in (4, 1, 3, 2)])
    before = raw.copy()
    result = quarterly_flows(raw, as_of=_AS_OF)
    pd.testing.assert_frame_equal(before, raw)
    assert result.quarter_value.tolist() == [1, 3, 5, 7]
    year = result.iloc[-1]
    assert year.period_start == "2024-10-01"
    assert year.ttm_value == sum([1, 3, 5, 7])
    assert year.ttm_start == "2024-01-01"
    assert year.ttm_available_at == pd.Timestamp("2025-01-20T00:00:00Z")
    assert set(year.ttm_sources) == set(raw.accession)


def test_external_facts_columns_are_discoverable_and_accept_utc_strings():
    notes = catalog.describe("research.quarterly_flows")["notes"]
    first = fact(1, 100)
    half = fact(2, 260, ytd=True)
    raw = pd.DataFrame([first, half])
    assert all(field in notes for field in raw.columns)
    raw["available_at"] = ["2024-04-24T20:05:00Z", "2024-07-24T20:05:00Z"]
    before = quarterly_flows(raw, as_of="2024-07-24T20:00:00Z")
    assert before.period_end.tolist() == [first["period_end"]]
    q2 = quarterly_flows(raw, as_of=raw.available_at.iloc[-1]).iloc[-1]
    assert q2.quarter_method == "cumulative_difference"
    assert q2.quarter_value == half["value"] - first["value"]
    assert q2.period_start == "2024-04-01"
    assert set(q2.quarter_sources) == set(raw.accession)


def test_annual_minus_three_direct_quarters_and_contiguity():
    rows = [fact(n, n) for n in (1, 2, 3)] + [fact(4, 12, ytd=True)]
    result = quarterly_flows(pd.DataFrame(rows), as_of=_AS_OF)
    year = result.iloc[-1]
    assert year.quarter_value == 12 - sum([1, 2, 3])
    assert year.quarter_method == "annual_minus_three_quarters"
    rows[1]["period_start"] = "2024-04-02"
    broken = quarterly_flows(pd.DataFrame(rows), as_of=_AS_OF).iloc[-1]
    assert pd.isna(broken.quarter_value)
    assert pd.isna(broken.ttm_value)
    assert broken.quarter_reason


def test_latest_revision_and_inclusive_aware_cutoff():
    rows = [fact(n, 2) for n in (1, 2, 3, 4)]
    revision = {
        **rows[0],
        "available_at": pd.Timestamp("2025-02-01T01:00:00Z"),
        "accession": "amended",
        "value": 5,
    }
    facts = pd.DataFrame([revision, *rows])
    early = quarterly_flows(facts, as_of="2025-01-31T23:59:59Z").iloc[-1]
    assert early.ttm_value == sum([2, 2, 2, 2]) and "amended" not in early.ttm_sources
    late = quarterly_flows(facts, as_of=revision["available_at"]).iloc[-1]
    assert late.ttm_value == sum([5, 2, 2, 2]) and "amended" in late.ttm_sources
    assert late.ttm_available_at == revision["available_at"]
    assert quarterly_flows(facts, as_of="2025-01-31").iloc[-1].ttm_value == late.ttm_value
    with pytest.raises(ValueError, match="timezone"):
        quarterly_flows(facts, as_of="2025-02-01T01:00:00")
    with pytest.raises(ValueError, match="Conflicting"):
        quarterly_flows(pd.DataFrame([rows[0], {**rows[0], "value": 1}]), as_of=_AS_OF)


def test_ratios_cannot_redate_a_ttm_with_a_later_revision():
    rows = [fact(n, 10, concept="NetIncomeLoss") for n in (1, 2, 3, 4)]
    amended = pd.Timestamp("2025-02-01T01:00Z")
    revision = {**rows[0], "value": 20, "accession": "revised", "available_at": amended}
    facts = pd.DataFrame([*rows, revision])
    cap = {("0001", "2024-12-31", "USD"): 1000}
    earlier = amended - pd.Timedelta(seconds=1)
    original = quarterly_flows(facts, as_of=earlier)
    latest = quarterly_flows(facts, as_of=amended)
    assert financial_ratios(original, market_cap=cap).iloc[-1].pe == 1000 / 40
    assert financial_ratios(latest, market_cap=cap).iloc[-1].pe == 1000 / 50
    # Even a single year-end row carries the later revision in its TTM evidence.
    with pytest.raises(ValueError, match=r"ttm.*as_of"):
        financial_ratios(latest.tail(1).assign(as_of=earlier), market_cap=cap)


def test_differencing_uses_consistent_revisions():
    first, ytd = fact(1, 1), fact(2, 3, ytd=True)
    repeat = {**first, "available_at": pd.Timestamp("2025-02-01T00:00Z"), "accession": "v2"}
    current = quarterly_flows(pd.DataFrame([repeat, first, ytd]), as_of=_AS_OF)
    assert current.iloc[-1].quarter_value == ytd["value"] - first["value"]
    changed = quarterly_flows(pd.DataFrame([{**repeat, "value": 2}, first, ytd]), as_of=_AS_OF)
    assert changed.iloc[-1].quarter_reason == "prefix_revised_after_total"


def test_reconfirmed_total_can_support_a_revised_quarter():
    q1, half = fact(1, 100), fact(2, 250, ytd=True)
    amendment = {"available_at": pd.Timestamp("2024-09-01T12:00Z"), "accession": "amendment"}
    amended_q1 = {**q1, **amendment, "value": 110}
    repeated = {**half, "available_at": pd.Timestamp("2024-10-01T12:00Z"), "accession": "repeat"}
    facts = pd.DataFrame([repeated, {**half, **amendment}, q1, amended_q1, half])
    original = quarterly_flows(facts, as_of="2024-08-31").iloc[-1]
    assert original.quarter_value == half["value"] - q1["value"]
    revised = quarterly_flows(facts, as_of=_AS_OF).iloc[-1]
    assert revised.quarter_value == half["value"] - amended_q1["value"]
    assert revised.quarter_available_at == amendment["available_at"]
    assert revised.quarter_sources == ("amendment",)


def test_no_mixing_entities_or_units_or_bridging_missing_quarters():
    rows = [fact(n, 100) for n in (1, 2, 4)] + [
        {**fact(3, 300), "unit": "EUR"},
        fact(3, 2, issuer="0002"),
    ]
    result = quarterly_flows(pd.DataFrame(rows), as_of=_AS_OF)
    assert result.ttm_value.isna().all()
    assert result.ttm_reason.notna().all()
    assert len(result) == len(rows)


def test_ratios_preserve_provenance_and_market_cap_units():
    values = {
        "RevenueFromContractWithCustomerExcludingAssessedTax": 100,
        "GrossProfit": 50,
        "OperatingIncomeLoss": 25,
        "NetIncomeLoss": 10,
        "NetCashProvidedByUsedInOperatingActivities": 12,
        "PaymentsToAcquirePropertyPlantAndEquipment": 2,
    }
    raw = pd.DataFrame([fact(n, v, concept=k) for n in (1, 2, 3, 4) for k, v in values.items()])
    flows = quarterly_flows(raw, as_of=_AS_OF)
    ratios = financial_ratios(flows, market_cap={("0001", "2024-12-31", "USD"): 800})
    year = ratios.iloc[-1]
    assert year.issues == {}
    expected = {
        "gross_margin": 0.5,
        "operating_margin": 0.25,
        "net_margin": 0.1,
        "cash_conversion": 1.2,
        "free_cash_flow": 40,
        "fcf_margin": 0.1,
        "pe": 20,
        "ps": 2,
        "fcf_yield": 0.05,
    }
    assert year[list(expected)].to_dict() == pytest.approx(expected)
    assert len(year.sources["NetIncomeLoss"]) == len(_PERIODS)
    assert "missing_ttm_input" in ratios.iloc[0].issues.values()
    mismatch = financial_ratios(flows, market_cap={("0001", "2024-12-31", "EUR"): 800})
    assert mismatch.iloc[-1].issues["pe"] == "missing_market_cap"


def test_no_pe_on_loss_or_fcf_on_ambiguous_sign():
    raw = pd.DataFrame(
        [
            fact(n, -10, concept=concept)
            for n in (1, 2, 3, 4)
            for concept in (
                "NetIncomeLoss",
                "NetCashProvidedByUsedInOperatingActivities",
                "PaymentsToAcquirePropertyPlantAndEquipment",
            )
        ]
    )
    year = financial_ratios(
        quarterly_flows(raw, as_of=_AS_OF), market_cap={("0001", "2024-12-31", "USD"): 150}
    ).iloc[-1]
    assert year.issues["pe"] == "nonpositive_denominator"
    assert year.issues["free_cash_flow"] == "negative_capex_payments"
    assert pd.isna(year.pe) and pd.isna(year.free_cash_flow)


def test_unsupported_and_ambiguous_inputs():
    raw = pd.DataFrame([fact(n, 10) for n in (1, 2, 3, 4)])
    with pytest.raises(ValueError, match="additive"):
        quarterly_flows(raw.assign(concept="EarningsPerShareBasic"), as_of=_AS_OF)
    with pytest.raises(ValueError, match="currency"):
        quarterly_flows(raw.assign(dimensions="product"), as_of=_AS_OF)
    with pytest.raises(ValueError, match="timezone-aware"):
        quarterly_flows(
            raw.assign(available_at=raw.available_at.dt.tz_localize(None)), as_of=_AS_OF
        )
    assert quarterly_flows(raw, as_of="2024-01-01").empty
    flows = quarterly_flows(raw, as_of=_AS_OF)
    mixed = flows.copy()
    mixed.loc[0, "as_of"] = quarterly_flows(raw, as_of="2024-06-01").iloc[0].as_of
    with pytest.raises(ValueError, match="mix as_of"):
        financial_ratios(mixed)
    with pytest.raises(ValueError, match="Select one revenue"):
        financial_ratios(pd.concat([flows, flows.assign(concept="SalesRevenueNet")]))


@pytest.mark.parametrize(
    ("column", "values", "error"),
    [
        ("unit", ["USD", 1], "currency"),
        ("unit", [1, 2], "currency"),
        ("value", [True, 1], "finite"),
        ("value", [1, np.bool_(False)], "finite"),
    ],
)
def test_external_facts_reject_non_string_currencies_and_boolean_amounts(column, values, error):
    raw = pd.DataFrame([fact(1, 100), fact(2, 260, ytd=True)])
    raw[column] = values
    with pytest.raises(ValueError, match=error):
        quarterly_flows(raw, as_of=_AS_OF)


_TREND_DATE = "2025-04-30"
_CAP = {("0001", "2025-03-31", "USD"): 840}
_CASH = "NetCashProvidedByUsedInOperatingActivities"
_PAYMENTS = "PaymentsToAcquirePropertyPlantAndEquipment"


def _five_quarters(**values):
    rows = []
    for tag, (prior, current) in values.items():
        rows.extend(fact(n, prior, concept=tag) for n in range(1, 5))
        rows.append(
            {
                **fact(1, current, concept=tag),
                "period_start": "2025-01-01",
                "period_end": "2025-03-31",
                "accession": f"{tag}-2025",
                "available_at": pd.Timestamp("2025-04-20T00:00Z"),
            }
        )
    return pd.DataFrame(rows)


def test_trends_compare_single_quarters_and_use_trailing_valuation():
    raw = _five_quarters(
        Revenues=(100, 120),
        GrossProfit=(50, 60),
        OperatingIncomeLoss=(25, 30),
        NetIncomeLoss=(10, 15),
        NetCashProvidedByUsedInOperatingActivities=(12, 21),
        PaymentsToAcquirePropertyPlantAndEquipment=(2, 3),
    )
    flows = quarterly_flows(raw, as_of=_TREND_DATE)
    trends = earnings_trends(flows.iloc[::-1], market_cap=_CAP)
    assert trends.iloc[-2].issues["revenue_yoy"] == "need_five_contiguous_quarters"
    latest = trends.iloc[-1]
    assert latest.issues == {}
    assert latest.prior_period_end == "2024-03-31"
    assert latest.quarter_inputs[_CASH] - latest.quarter_inputs[_PAYMENTS] == 21 - 3
    expected = {
        "revenue_yoy": 0.2,
        "operating_income_yoy": 0.2,
        "net_income_yoy": 0.5,
        "operating_cash_flow_yoy": 0.75,
        "free_cash_flow_yoy": 0.8,
        "net_margin_yoy_change": 0.025,
        "cash_conversion_yoy_change": 0.2,
        "fcf_margin_yoy_change": 0.05,
        "pe": 840 / 45,
        "ps": 840 / 420,
        "price_to_fcf": 840 / 48,
        "fcf_yield": 48 / 840,
    }
    assert latest[list(expected)].to_dict() == pytest.approx(expected)


def test_trends_never_cross_gaps_issuers_units_or_revenue_tags():
    raw = _five_quarters(Revenues=(100, 120), NetIncomeLoss=(10, 15))
    raw.loc[0, "concept"] = "SalesRevenueNet"
    missing = raw.index[(raw.concept == "NetIncomeLoss") & (raw.period_end == "2024-06-30")]
    gap = raw.loc[missing]
    other = pd.concat([raw.drop(missing), gap.assign(unit="EUR"), gap.assign(issuer_id="0002")])
    trends = earnings_trends(quarterly_flows(other, as_of=_TREND_DATE))
    current = trends.loc[trends.period_end == "2025-03-31"].iloc[0]
    assert current.issues["revenue_yoy"] == "missing_comparable_input"
    assert current.issues["net_income_yoy"] == "missing_comparable_input"
    assert current.issues["price_to_fcf"] == "missing_market_cap"
    assert pd.isna(current.net_margin_yoy_change)
    missing_period = raw.loc[raw.period_end != "2024-06-30"]
    last = earnings_trends(quarterly_flows(missing_period, as_of=_TREND_DATE)).iloc[-1]
    assert last.issues["net_income_yoy"] == "need_five_contiguous_quarters"


def test_trends_distinguish_growth_bases_from_signed_cash_yield():
    raw = _five_quarters(
        Revenues=(100, 120),
        OperatingIncomeLoss=(0, 10),
        NetIncomeLoss=(-1, 2),
        NetCashProvidedByUsedInOperatingActivities=(1, 1),
        PaymentsToAcquirePropertyPlantAndEquipment=(2, 2),
    )
    row = earnings_trends(quarterly_flows(raw, as_of=_TREND_DATE), market_cap=_CAP).iloc[-1]
    for name in ("operating_income_yoy", "net_income_yoy", "free_cash_flow_yoy"):
        assert pd.isna(row[name]) and row.issues[name] == "nonpositive_prior_quarter"
    for name in ("cash_conversion_yoy_change", "pe", "price_to_fcf"):
        assert pd.isna(row[name]) and row.issues[name] == "nonpositive_denominator"
    assert row.fcf_yield == pytest.approx(-4 / 840)
    assert row.net_margin_yoy_change == pytest.approx(2 / 120 + 1 / 100)


def test_trends_include_prior_filing_revision_only_once_visible():
    raw = _five_quarters(NetIncomeLoss=(10, 15))
    raw.loc[0, "period_start"] = "2023-12-25"  # 14-week prior quarter
    amended_at = pd.Timestamp("2025-05-01T22:00Z")
    revision = raw.iloc[:1].assign(available_at=amended_at, value=12, accession="amendment")
    facts = pd.concat([raw, revision], ignore_index=True)
    before = quarterly_flows(facts, as_of=_TREND_DATE)
    after = quarterly_flows(facts, as_of=amended_at)
    assert earnings_trends(before).iloc[-1].net_income_yoy == pytest.approx(0.5)
    latest = earnings_trends(after).iloc[-1]
    assert latest.net_income_yoy == pytest.approx(0.25)
    assert latest.prior_quarter_sources["NetIncomeLoss"] == ("amendment",)
    assert latest.trend_available_at == amended_at > latest.ttm_available_at
    with pytest.raises(ValueError, match="as_of"):
        earnings_trends(after.assign(as_of=before.as_of))
    with pytest.raises(ValueError, match="mix as_of"):
        earnings_trends(pd.concat([before, after]))


def test_trends_reject_irregular_fiscal_spacing_even_with_a_valid_ttm():
    raw = _five_quarters(Revenues=(100, 120))
    # Quarter ends are one year apart, but their starts are 381 days apart.
    raw.loc[0, "period_start"] = "2023-12-23"
    raw.loc[3, "period_end"] = "2025-01-06"
    raw.loc[4, "period_start"] = "2025-01-07"
    row = earnings_trends(quarterly_flows(raw, as_of=_TREND_DATE)).iloc[-1]
    assert row.inputs["Revenues"] == 3 * 100 + 120
    assert pd.isna(row.revenue_yoy)
    assert row.issues["revenue_yoy"] == "incomparable_fiscal_periods"
