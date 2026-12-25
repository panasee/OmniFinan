"""Dimension map, changes and trend summaries for the legacy macro report."""

from datetime import datetime
from typing import Any

import pandas as pd

MACRO_DIMENSION_MAP: dict[str, str] = {
    # Growth
    "us_real_gdp_latest_quarter": "growth",
    "us_real_gdp_qoq_annualized": "growth",
    "us_real_gdp_yoy": "growth",
    "us_gdp_growth": "growth",
    "us_industrial_production": "growth",
    "us_retail_sales": "growth",
    "us_consumer_confidence_cb": "growth",
    "us_consumer_sentiment_michigan": "growth",
    "us_non_farm_payrolls": "growth",
    "us_unemployment_rate": "growth",
    "us_initial_jobless_claims": "growth",
    "us_pmi_manufacturing": "growth",
    "us_pmi_services": "growth",
    "china_gdp_yoy": "growth",
    "china_pmi_manufacturing": "growth",
    "china_pmi_services": "growth",
    "china_pmi_non_manufacturing": "growth",
    "china_retail_sales_yoy": "growth",
    "china_fixed_asset_investment_yoy": "growth",
    "china_exports_yoy": "growth",
    "china_trade_balance": "growth",
    "china_urban_unemployment": "growth",
    "sg_gdp_growth": "growth",
    "sg_gdp_yoy": "growth",
    "sg_exports_growth": "growth",
    "sg_unemployment_rate": "growth",
    "sg_current_account_gdp": "growth",
    "sg_imports_growth": "growth",
    # Inflation
    "us_cpi_yoy": "inflation",
    "us_core_cpi_yoy": "inflation",
    "us_core_pce_price": "inflation",
    "us_breakeven_10y": "inflation",
    "china_cpi_mom": "inflation",
    "china_ppi_yoy": "inflation",
    "sg_inflation_cpi": "inflation",
    "sg_cpi_yoy": "inflation",
    "world_inflation": "inflation",
    "world_gdp_growth": "growth",
    # Liquidity
    "fed_policy_rate": "liquidity",
    "pboc_policy_rate": "liquidity",
    "sofr": "liquidity",
    "us_m2": "liquidity",
    "china_m2_yoy": "liquidity",
    "china_fx_reserves": "liquidity",
    "sg_broad_money_growth": "liquidity",
    "us_central_bank_total_assets": "liquidity",
    "china_central_bank_balance_sheet": "liquidity",
    "us_real_rate_10y": "liquidity",
    "us_real_interest_rate": "liquidity",
    "sg_real_interest_rate": "liquidity",
    "us_treasury_2y": "liquidity",
    "us_treasury_10y": "liquidity",
    "us_term_spread_10y_2y": "liquidity",
    "us_term_spread_10y2y": "liquidity",
    "china_shibor_3m": "liquidity",
    "china_lpr_1y": "liquidity",
    "sg_policy_rate": "liquidity",
    "sg_government_bond_10y": "liquidity",
    "jp_short_rate_3m": "liquidity",
    "jp_government_bond_10y": "liquidity",
    "jp_policy_rate": "liquidity",
    "eu_short_rate_3m": "liquidity",
    "eu_government_bond_10y": "liquidity",
    # Credit
    "us_corporate_bbb_oas": "credit",
    "us_business_loan_delinquency_rate": "credit",
    "us_bank_loan_growth_yoy": "credit",
    "china_social_financing": "credit",
    "china_bank_financing": "credit",
    "china_bank_loan_growth": "credit",
    "china_real_estate_financing": "credit",
    # Market
    "us_equity_sp500": "market_feedback",
    "us_vix": "market_feedback",
    "us_dollar_index_broad": "market_feedback",
    "commodity_wti_crude": "market_feedback",
    "commodity_copper": "market_feedback",
    "sg_usd_fx": "market_feedback",
    "jp_usd_fx": "market_feedback",
    "eu_usd_fx": "market_feedback",
    "eu_industrial_confidence_indicator": "growth",
}


def _macro_country_from_key(key: str) -> str:
    if key.startswith("us_") or key in {"fed_policy_rate", "sofr"}:
        return "US"
    if key.startswith("china_") or key == "pboc_policy_rate":
        return "CN"
    if key.startswith("sg_"):
        return "SG"
    if key.startswith("jp_"):
        return "JP"
    if key.startswith("eu_"):
        return "EU"
    if key.startswith("world_") or key.startswith("commodity_"):
        return "GLOBAL"
    return "GLOBAL"


def _macro_frequency(dates: list[datetime]) -> str:
    if len(dates) < 2:
        return "unknown"
    diffs = sorted(
        (
            (dates[i] - dates[i - 1]).days
            for i in range(1, len(dates))
            if (dates[i] - dates[i - 1]).days > 0
        )
    )
    if not diffs:
        return "unknown"
    median = diffs[len(diffs) // 2]
    if median <= 10:
        return "daily"
    if median <= 45:
        return "monthly"
    if median <= 120:
        return "quarterly"
    return "annual"


def _macro_steps_for_frequency(freq: str) -> dict[str, int]:
    if freq == "daily":
        return {"mom": 21, "qoq": 63, "yoy": 252}
    if freq == "monthly":
        return {"mom": 1, "qoq": 3, "yoy": 12}
    if freq == "quarterly":
        return {"mom": 1, "qoq": 1, "yoy": 4}
    if freq == "annual":
        return {"mom": 1, "qoq": 1, "yoy": 1}
    return {}


def _macro_change(values: list[float], steps: int) -> dict[str, float] | None:
    if steps <= 0 or len(values) <= steps:
        return None
    curr = values[-1]
    prev = values[-1 - steps]
    delta = curr - prev
    pct = None
    if prev != 0:
        pct = delta / abs(prev)
    out: dict[str, float] = {"current": curr, "previous": prev, "delta": delta}
    if pct is not None:
        out["delta_pct"] = pct
    return out


def _macro_trend(values: list[float], lookback: int = 3) -> str:
    if len(values) < lookback + 1:
        return "insufficient"
    start = values[-(lookback + 1)]
    end = values[-1]
    base = max(abs(start), 1e-9)
    rel = (end - start) / base
    if rel > 0.01:
        return "up"
    if rel < -0.01:
        return "down"
    return "flat"


def structure_macro_indicators(macro_payload: dict[str, Any]) -> dict[str, Any]:
    """Transform raw macro payload into LLM/analysis friendly structured format."""
    series = macro_payload.get("series", {}) if isinstance(macro_payload, dict) else {}
    cards: dict[str, dict[str, Any]] = {}
    chart_long: list[dict[str, Any]] = []
    dimension_buckets: dict[str, list[str]] = {
        "growth": [],
        "inflation": [],
        "liquidity": [],
        "credit": [],
        "market_feedback": [],
        "other": [],
    }

    for key, payload in series.items():
        if not isinstance(payload, dict):
            continue
        observations = payload.get("observations", [])
        parsed: list[tuple[datetime, float]] = []
        if isinstance(observations, list):
            for row in observations:
                if not isinstance(row, dict):
                    continue
                d = row.get("date")
                v = row.get("value")
                if not isinstance(d, str) or not isinstance(v, int | float):
                    continue
                try:
                    parsed.append((datetime.strptime(d[:10], "%Y-%m-%d"), float(v)))
                except ValueError:
                    continue
        parsed.sort(key=lambda x: x[0])
        dates = [d for d, _ in parsed]
        values = [v for _, v in parsed]
        freq = _macro_frequency(dates)
        steps = _macro_steps_for_frequency(freq)
        latest_value = values[-1] if values else None
        latest_date = dates[-1].strftime("%Y-%m-%d") if dates else None
        mom = _macro_change(values, steps.get("mom", 0)) if steps else None
        qoq = _macro_change(values, steps.get("qoq", 0)) if steps else None
        yoy = _macro_change(values, steps.get("yoy", 0)) if steps else None
        trend_short = _macro_trend(values, lookback=3)
        trend_medium = _macro_trend(values, lookback=6)
        volatility = None
        if len(values) >= 6:
            volatility = float(pd.Series(values[-24:]).pct_change().dropna().std())

        dimension = MACRO_DIMENSION_MAP.get(key, "other")
        country = _macro_country_from_key(key)
        card = {
            "key": key,
            "dimension": dimension,
            "country": country,
            "source": payload.get("source"),
            "frequency": freq,
            "latest_value": latest_value,
            "latest_date": latest_date,
            "trend_short": trend_short,
            "trend_medium": trend_medium,
            "mom": mom,
            "qoq": qoq,
            "yoy": yoy,
            "volatility": volatility,
            "obs_count": len(values),
            "error": payload.get("error"),
        }
        cards[key] = card
        dimension_buckets.setdefault(dimension, []).append(key)

        for d, v in parsed:
            chart_long.append(
                {
                    "key": key,
                    "date": d.strftime("%Y-%m-%d"),
                    "value": v,
                    "dimension": dimension,
                    "country": country,
                    "source": payload.get("source"),
                }
            )

    coverage = {
        "total_metrics": len(cards),
        "ok_metrics": sum(1 for c in cards.values() if c.get("error") is None and c.get("obs_count", 0) > 0),
        "error_metrics": sum(1 for c in cards.values() if c.get("error")),
        "empty_metrics": sum(1 for c in cards.values() if c.get("obs_count", 0) == 0),
    }

    return {
        "meta": {
            "snapshot_at": macro_payload.get("snapshot_at") if isinstance(macro_payload, dict) else None,
            "source_policy": macro_payload.get("source_policy") if isinstance(macro_payload, dict) else None,
            "coverage": coverage,
        },
        "dimensions": {
            dim: [cards[k] for k in keys]
            for dim, keys in dimension_buckets.items()
        },
        "metrics": cards,
        "chart_data": {
            "long": chart_long,
        },
    }
