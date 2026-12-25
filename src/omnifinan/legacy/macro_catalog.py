"""Legacy indicator definitions and routing to the configured sources."""

from datetime import UTC, datetime
from typing import Any

import pandas as pd

from .macro_series import (
    MACRO_SOURCE_POLICY_VERSION,
    _clone_series_payload,
    _derived_growth_from_level_payload,
    _first_non_empty_payload,
    _macro_error_payload,
    _normalize_macro_series,
    _payload_latest_date,
    _rebase_index_payload,
)


def collect_macro_indicators(
    start_date: str | None = None,
    end_date: str | None = None,
    include_series: list[str] | None = None,
    force: bool = False,
    *,
    _akshare_fetch_series,
    _dbnomics_fetch_series,
    _fred_fetch_series,
    _load_us_pmi_series_with_fallback,
    _mas_fetch_sg_10y_yield,
    _world_bank_fetch_series,
    _yfinance_fetch_series,
) -> dict[str, Any]:
    """Fetch macro indicators with fixed source policy.

    Fixed sources:
    - China: AkShare wrappers for official China sources (NBS/PBOC/SAFE, etc.)
    - International: FRED / IMF / World Bank only
    """
    # This function fetches directly from providers and does not use UnifiedDataService cache.
    # Keep `force` for API compatibility with service-level refresh control.
    _ = force
    results: dict[str, Any] = {"series": {}}
    include = set(include_series) if include_series else None

    def _want(key: str) -> bool:
        return include is None or key in include

    # International: FRED / IMF / World Bank (fixed)
    if _want("fed_policy_rate"):
        results["series"]["fed_policy_rate"] = _fred_fetch_series(
            series_name="fed_policy_rate",
            series_id="FEDFUNDS",
            start_date=start_date,
            end_date=end_date,
        )
    if _want("sofr"):
        results["series"]["sofr"] = _fred_fetch_series(
            series_name="sofr",
            series_id="SOFR",
            start_date=start_date,
            end_date=end_date,
        )
    if _want("us_cpi_yoy"):
        results["series"]["us_cpi_yoy"] = _fred_fetch_series(
            series_name="us_cpi_yoy",
            series_id="CPIAUCSL",
            start_date=start_date,
            end_date=end_date,
            transform="yoy",
        )
    if _want("us_core_pce_price"):
        results["series"]["us_core_pce_price"] = _fred_fetch_series(
            series_name="us_core_pce_price",
            series_id="PCEPILFE",
            start_date=start_date,
            end_date=end_date,
            transform="yoy",
        )
    if _want("us_unemployment_rate"):
        results["series"]["us_unemployment_rate"] = _fred_fetch_series(
            series_name="us_unemployment_rate",
            series_id="UNRATE",
            start_date=start_date,
            end_date=end_date,
        )
    if _want("us_non_farm_payrolls"):
        results["series"]["us_non_farm_payrolls"] = _fred_fetch_series(
            series_name="us_non_farm_payrolls",
            series_id="PAYEMS",
            start_date=start_date,
            end_date=end_date,
        )
    if _want("us_initial_jobless_claims"):
        results["series"]["us_initial_jobless_claims"] = _fred_fetch_series(
            series_name="us_initial_jobless_claims",
            series_id="ICSA",
            start_date=start_date,
            end_date=end_date,
        )
    if _want("us_retail_sales"):
        results["series"]["us_retail_sales"] = _fred_fetch_series(
            series_name="us_retail_sales",
            series_id="RSAFS",
            start_date=start_date,
            end_date=end_date,
        )
    if _want("us_consumer_confidence_cb"):
        results["series"]["us_consumer_confidence_cb"] = _fred_fetch_series(
            series_name="us_consumer_confidence_cb",
            series_id="USACSCICP02STSAM",
            start_date=start_date,
            end_date=end_date,
        )
    if _want("us_consumer_sentiment_michigan"):
        # Prefer FRED for timeliness/stability (AkShare feed can lag).
        results["series"]["us_consumer_sentiment_michigan"] = _fred_fetch_series(
            series_name="us_consumer_sentiment_michigan",
            series_id="UMCSENT",
            start_date=start_date,
            end_date=end_date,
        )
    if _want("us_industrial_production"):
        results["series"]["us_industrial_production"] = _fred_fetch_series(
            series_name="us_industrial_production",
            series_id="INDPRO",
            start_date=start_date,
            end_date=end_date,
        )
    need_gdp_level = any(
        _want(k)
        for k in ("us_real_gdp_latest_quarter", "us_real_gdp_qoq_annualized", "us_real_gdp_yoy", "us_gdp_growth")
    )
    us_real_gdp_level = None
    if need_gdp_level:
        us_real_gdp_level = _fred_fetch_series(
            series_name="us_real_gdp_latest_quarter",
            series_id="GDPC1",
            start_date=start_date,
            end_date=end_date,
        )
    if _want("us_real_gdp_latest_quarter") and us_real_gdp_level is not None:
        results["series"]["us_real_gdp_latest_quarter"] = us_real_gdp_level
    if _want("us_real_gdp_qoq_annualized") and us_real_gdp_level is not None:
        results["series"]["us_real_gdp_qoq_annualized"] = _derived_growth_from_level_payload(
            us_real_gdp_level,
            series_name="us_real_gdp_qoq_annualized",
            periods=1,
            source="derived:fred:GDPC1:qoq_annualized",
            annualize=True,
        )
    if _want("us_real_gdp_yoy") and us_real_gdp_level is not None:
        results["series"]["us_real_gdp_yoy"] = _derived_growth_from_level_payload(
            us_real_gdp_level,
            series_name="us_real_gdp_yoy",
            periods=4,
            source="derived:fred:GDPC1:yoy",
        )
    if _want("us_core_cpi_yoy"):
        results["series"]["us_core_cpi_yoy"] = _fred_fetch_series(
        series_name="us_core_cpi_yoy",
        series_id="CPILFESL",
        start_date=start_date,
        end_date=end_date,
        transform="yoy",
    )
    if _want("us_breakeven_10y"):
        results["series"]["us_breakeven_10y"] = _fred_fetch_series(
        series_name="us_breakeven_10y",
        series_id="T10YIE",
        start_date=start_date,
        end_date=end_date,
    )
    if _want("us_m2"):
        results["series"]["us_m2"] = _fred_fetch_series(
        series_name="us_m2",
        series_id="M2SL",
        start_date=start_date,
        end_date=end_date,
    )
    if _want("us_central_bank_total_assets"):
        results["series"]["us_central_bank_total_assets"] = _fred_fetch_series(
        series_name="us_central_bank_total_assets",
        series_id="WALCL",
        start_date=start_date,
        end_date=end_date,
    )
    if _want("us_real_rate_10y"):
        results["series"]["us_real_rate_10y"] = _fred_fetch_series(
        series_name="us_real_rate_10y",
        series_id="DFII10",
        start_date=start_date,
        end_date=end_date,
    )
    if _want("us_treasury_2y"):
        results["series"]["us_treasury_2y"] = _fred_fetch_series(
        series_name="us_treasury_2y",
        series_id="DGS2",
        start_date=start_date,
        end_date=end_date,
    )
    if _want("us_treasury_10y"):
        results["series"]["us_treasury_10y"] = _fred_fetch_series(
        series_name="us_treasury_10y",
        series_id="DGS10",
        start_date=start_date,
        end_date=end_date,
    )
    if _want("us_term_spread_10y_2y"):
        results["series"]["us_term_spread_10y_2y"] = _fred_fetch_series(
        series_name="us_term_spread_10y_2y",
        series_id="T10Y2Y",
        start_date=start_date,
        end_date=end_date,
    )
    if _want("us_term_spread_10y2y"):
        if "us_term_spread_10y_2y" in results["series"]:
            results["series"]["us_term_spread_10y2y"] = _clone_series_payload(
                results["series"]["us_term_spread_10y_2y"],
                series_name="us_term_spread_10y2y",
                source="alias:fred:T10Y2Y",
            )
        else:
            results["series"]["us_term_spread_10y2y"] = _fred_fetch_series(
                series_name="us_term_spread_10y2y",
                series_id="T10Y2Y",
                start_date=start_date,
                end_date=end_date,
            )
    if _want("us_corporate_bbb_oas"):
        results["series"]["us_corporate_bbb_oas"] = _fred_fetch_series(
        series_name="us_corporate_bbb_oas",
        series_id="BAMLC0A4CBBB",
        start_date=start_date,
        end_date=end_date,
    )
    if _want("us_business_loan_delinquency_rate"):
        results["series"]["us_business_loan_delinquency_rate"] = _fred_fetch_series(
        series_name="us_business_loan_delinquency_rate",
        series_id="DRBLACBS",
        start_date=start_date,
        end_date=end_date,
    )
    if _want("us_bank_loan_growth_yoy"):
        us_bank_loan_level = _fred_fetch_series(
            series_name="us_bank_loans_level",
            series_id="BUSLOANS",
            start_date=start_date,
            end_date=end_date,
        )
        results["series"]["us_bank_loan_growth_yoy"] = _derived_growth_from_level_payload(
            us_bank_loan_level,
            series_name="us_bank_loan_growth_yoy",
            periods=12,
            source="derived:fred:BUSLOANS:yoy",
        )
    if _want("us_equity_sp500"):
        results["series"]["us_equity_sp500"] = _fred_fetch_series(
        series_name="us_equity_sp500",
        series_id="SP500",
        start_date=start_date,
        end_date=end_date,
    )
    if _want("us_vix"):
        results["series"]["us_vix"] = _fred_fetch_series(
        series_name="us_vix",
        series_id="VIXCLS",
        start_date=start_date,
        end_date=end_date,
    )
    if _want("us_dollar_index_broad"):
        # Prefer market-price source over FRED to avoid publication lag.
        results["series"]["us_dollar_index_broad"] = _yfinance_fetch_series(
        series_name="us_dollar_index_broad",
        ticker="DX-Y.NYB",
        start_date=start_date,
        end_date=end_date,
    )
    if _want("commodity_wti_crude"):
        # Prefer futures market price over FRED spot series to avoid publication lag/gaps.
        results["series"]["commodity_wti_crude"] = _yfinance_fetch_series(
        series_name="commodity_wti_crude",
        ticker="CL=F",
        start_date=start_date,
        end_date=end_date,
    )
    if _want("commodity_copper"):
        results["series"]["commodity_copper"] = _fred_fetch_series(
        series_name="commodity_copper",
        series_id="PCOPPUSDM",
        start_date=start_date,
        end_date=end_date,
    )
    # Singapore focus (single-source per metric, mostly World Bank + selected FRED FX).
    if _want("sg_gdp_growth"):
        results["series"]["sg_gdp_growth"] = _world_bank_fetch_series(
        series_name="sg_gdp_growth",
        indicator="NY.GDP.MKTP.KD.ZG",
        country="SGP",
        start_date=start_date,
        end_date=end_date,
    )
    if _want("sg_gdp_yoy"):
        if "sg_gdp_growth" in results["series"]:
            results["series"]["sg_gdp_yoy"] = _clone_series_payload(
                results["series"]["sg_gdp_growth"],
                series_name="sg_gdp_yoy",
                source="alias:world_bank:SGP:NY.GDP.MKTP.KD.ZG",
            )
        else:
            results["series"]["sg_gdp_yoy"] = _world_bank_fetch_series(
                series_name="sg_gdp_yoy",
                indicator="NY.GDP.MKTP.KD.ZG",
                country="SGP",
                start_date=start_date,
                end_date=end_date,
            )
    if _want("sg_inflation_cpi"):
        results["series"]["sg_inflation_cpi"] = _world_bank_fetch_series(
        series_name="sg_inflation_cpi",
        indicator="FP.CPI.TOTL.ZG",
        country="SGP",
        start_date=start_date,
        end_date=end_date,
    )
    if _want("sg_cpi_yoy"):
        if "sg_inflation_cpi" in results["series"]:
            results["series"]["sg_cpi_yoy"] = _clone_series_payload(
                results["series"]["sg_inflation_cpi"],
                series_name="sg_cpi_yoy",
                source="alias:world_bank:SGP:FP.CPI.TOTL.ZG",
            )
        else:
            results["series"]["sg_cpi_yoy"] = _world_bank_fetch_series(
                series_name="sg_cpi_yoy",
                indicator="FP.CPI.TOTL.ZG",
                country="SGP",
                start_date=start_date,
                end_date=end_date,
            )
    if _want("sg_unemployment_rate"):
        results["series"]["sg_unemployment_rate"] = _world_bank_fetch_series(
        series_name="sg_unemployment_rate",
        indicator="SL.UEM.TOTL.ZS",
        country="SGP",
        start_date=start_date,
        end_date=end_date,
    )
    if _want("sg_exports_growth"):
        results["series"]["sg_exports_growth"] = _world_bank_fetch_series(
        series_name="sg_exports_growth",
        indicator="NE.EXP.GNFS.KD.ZG",
        country="SGP",
        start_date=start_date,
        end_date=end_date,
    )
    if _want("sg_imports_growth"):
        results["series"]["sg_imports_growth"] = _world_bank_fetch_series(
        series_name="sg_imports_growth",
        indicator="NE.IMP.GNFS.KD.ZG",
        country="SGP",
        start_date=start_date,
        end_date=end_date,
    )
    if _want("sg_current_account_gdp"):
        results["series"]["sg_current_account_gdp"] = _world_bank_fetch_series(
        series_name="sg_current_account_gdp",
        indicator="BN.CAB.XOKA.GD.ZS",
        country="SGP",
        start_date=start_date,
        end_date=end_date,
    )
    if _want("sg_real_interest_rate"):
        sg_real_interest_candidates = [
            _world_bank_fetch_series(
                series_name="sg_real_interest_rate",
                indicator="FR.INR.RINR",
                country="SGP",
                start_date=start_date,
                end_date=end_date,
            ),
            _world_bank_fetch_series(
                series_name="sg_real_interest_rate",
                indicator="FR.INR.LNDP",
                country="SGP",
                start_date=start_date,
                end_date=end_date,
            ),
        ]
        results["series"]["sg_real_interest_rate"] = _first_non_empty_payload(sg_real_interest_candidates)
    if _want("sg_broad_money_growth"):
        results["series"]["sg_broad_money_growth"] = _world_bank_fetch_series(
        series_name="sg_broad_money_growth",
        indicator="FM.LBL.BMNY.ZG",
        country="SGP",
        start_date=start_date,
        end_date=end_date,
    )
    if _want("sg_usd_fx"):
        results["series"]["sg_usd_fx"] = _yfinance_fetch_series(
        series_name="sg_usd_fx",
        ticker="SGD=X",
        start_date=start_date,
        end_date=end_date,
    )
    # Singapore policy-rate proxy fixed to World Bank interest-rate series (best available stable public endpoint).
    if _want("sg_policy_rate"):
        sg_policy_candidates = [
            _world_bank_fetch_series(
                series_name="sg_policy_rate",
                indicator="FR.INR.DPST",
                country="SGP",
                start_date=start_date,
                end_date=end_date,
            ),
            _world_bank_fetch_series(
                series_name="sg_policy_rate",
                indicator="FR.INR.LEND",
                country="SGP",
                start_date=start_date,
                end_date=end_date,
            ),
        ]
        results["series"]["sg_policy_rate"] = _first_non_empty_payload(sg_policy_candidates)
    # Singapore 10Y yield fixed to MAS SGS original-maturity 10Y page.
    if _want("sg_government_bond_10y"):
        results["series"]["sg_government_bond_10y"] = _mas_fetch_sg_10y_yield(
        series_name="sg_government_bond_10y",
        start_date=start_date,
        end_date=end_date,
    )
    # Japan/Europe cross-impact liquidity (only high-impact overlap with CN/US/SG).
    if _want("jp_short_rate_3m"):
        results["series"]["jp_short_rate_3m"] = _fred_fetch_series(
        series_name="jp_short_rate_3m",
        series_id="IR3TIB01JPM156N",
        start_date=start_date,
        end_date=end_date,
    )
    if _want("jp_government_bond_10y"):
        results["series"]["jp_government_bond_10y"] = _fred_fetch_series(
        series_name="jp_government_bond_10y",
        series_id="IRLTLT01JPM156N",
        start_date=start_date,
        end_date=end_date,
    )
    if _want("jp_usd_fx"):
        results["series"]["jp_usd_fx"] = _yfinance_fetch_series(
        series_name="jp_usd_fx",
        ticker="JPY=X",
        start_date=start_date,
        end_date=end_date,
    )
    if _want("eu_short_rate_3m"):
        results["series"]["eu_short_rate_3m"] = _fred_fetch_series(
        series_name="eu_short_rate_3m",
        series_id="IR3TIB01EZM156N",
        start_date=start_date,
        end_date=end_date,
    )
    if _want("eu_government_bond_10y"):
        results["series"]["eu_government_bond_10y"] = _fred_fetch_series(
        series_name="eu_government_bond_10y",
        series_id="IRLTLT01EZM156N",
        start_date=start_date,
        end_date=end_date,
    )
    if _want("eu_usd_fx"):
        results["series"]["eu_usd_fx"] = _yfinance_fetch_series(
        series_name="eu_usd_fx",
        ticker="EURUSD=X",
        start_date=start_date,
        end_date=end_date,
    )
    if _want("eu_industrial_confidence_indicator"):
        results["series"]["eu_industrial_confidence_indicator"] = _dbnomics_fetch_series(
            series_name="eu_industrial_confidence_indicator",
            provider_code="Eurostat",
            dataset_code="EI_BSSI_M_R2",
            series_code="M.BS-ICI-BAL.SA.EA20",
            start_date=start_date,
            end_date=end_date,
        )
    if _want("jp_policy_rate"):
        results["series"]["jp_policy_rate"] = _akshare_fetch_series(
            series_name="jp_policy_rate",
            fetcher_name="macro_japan_bank_rate",
            source="akshare:jp_macro:macro_japan_bank_rate",
            start_date=start_date,
            end_date=end_date,
            date_col="时间",
            value_col="现值",
        )
    # Backward-compatible alias: use the same canonical GDP YoY calculation source.
    if _want("us_gdp_growth"):
        if "us_real_gdp_yoy" not in results["series"] and us_real_gdp_level is not None:
            results["series"]["us_real_gdp_yoy"] = _derived_growth_from_level_payload(
                us_real_gdp_level,
                series_name="us_real_gdp_yoy",
                periods=4,
                source="derived:fred:GDPC1:yoy",
            )
        if "us_real_gdp_yoy" in results["series"]:
            results["series"]["us_gdp_growth"] = _clone_series_payload(
                results["series"]["us_real_gdp_yoy"],
                series_name="us_gdp_growth",
                source="alias:derived:fred:GDPC1:yoy",
            )
    if _want("us_real_interest_rate"):
        if "us_real_rate_10y" in results["series"]:
            results["series"]["us_real_interest_rate"] = _clone_series_payload(
                results["series"]["us_real_rate_10y"],
                series_name="us_real_interest_rate",
                source="alias:fred:REAINTRATREARAT10Y",
            )
        else:
            results["series"]["us_real_interest_rate"] = _fred_fetch_series(
                series_name="us_real_interest_rate",
                series_id="REAINTRATREARAT10Y",
                start_date=start_date,
                end_date=end_date,
            )
    # US PMI: AkShare official macro endpoints first; local manual file as fallback.
    if _want("us_pmi_manufacturing"):
        results["series"]["us_pmi_manufacturing"] = _load_us_pmi_series_with_fallback(
            series_name="us_pmi_manufacturing",
            ak_fetcher="macro_usa_ism_pmi",
            local_bucket="manufacturing",
            start_date=start_date,
            end_date=end_date,
        )
    if _want("us_pmi_services"):
        results["series"]["us_pmi_services"] = _load_us_pmi_series_with_fallback(
            series_name="us_pmi_services",
            ak_fetcher="macro_usa_ism_non_pmi",
            local_bucket="service",
            start_date=start_date,
            end_date=end_date,
        )
    # Global aggregates use World Bank WLD, which is stable for world-level totals/rates.
    if _want("world_gdp_growth"):
        results["series"]["world_gdp_growth"] = _world_bank_fetch_series(
        series_name="world_gdp_growth",
        indicator="NY.GDP.MKTP.KD.ZG",
        country="WLD",
        start_date=start_date,
        end_date=end_date,
    )
    if _want("world_inflation"):
        results["series"]["world_inflation"] = _world_bank_fetch_series(
        series_name="world_inflation",
        indicator="FP.CPI.TOTL.ZG",
        country="WLD",
        start_date=start_date,
        end_date=end_date,
    )
    # Reserve IMF fetches for Singapore/world extensions to avoid redundant US duplicates here.

    # China: AkShare wrappers for official China data sources (fixed)
    china_specs = [
        {
            # AkShare benchmark-rate series is often stale; use LPR 1Y as the operational policy proxy.
            "key": "pboc_policy_rate",
            "fetcher_name": "macro_china_lpr",
            "source": "alias:akshare:china_official:pboc:lpr1y",
            "date_col": "TRADE_DATE",
            "value_col": "LPR1Y",
        },
        {
            "key": "china_lpr_1y",
            "fetcher_name": "macro_china_lpr",
            "source": "akshare:china_official:pboc",
            "date_col": "TRADE_DATE",
            "value_col": "LPR1Y",
        },
        {"key": "china_shibor_3m", "fetcher_name": "macro_china_shibor_all", "source": "akshare:china_official:cfets"},
        {
            "key": "china_cpi_mom",
            "fetcher_name": "__dbnomics__NBS_M_A01030G_A01030G01",
            "source": "dbnomics:NBS/M_A01030G/A01030G01",
        },
        {
            "key": "china_ppi_yoy",
            "fetcher_name": "__dbnomics__NBS_M_A010801_A01080101",
            "source": "dbnomics:NBS/M_A010801/A01080101",
        },
        {"key": "china_gdp_yoy", "fetcher_name": "macro_china_gdp_yearly", "source": "akshare:china_official:nbs"},
        {
            "key": "china_pmi_manufacturing",
            "fetcher_name": "__dbnomics__NBS_M_A0B01_A0B0101",
            "source": "dbnomics:NBS/M_A0B01/A0B0101",
        },
        {
            "key": "china_pmi_services",
            "fetcher_name": "__dbnomics__NBS_M_A0B02_A0B020C",
            "source": "dbnomics:NBS/M_A0B02/A0B020C",
        },
        {"key": "china_pmi_non_manufacturing", "fetcher_name": "macro_china_non_man_pmi", "source": "akshare:china_official:nbs"},
        {
            "key": "china_urban_unemployment",
            "fetcher_name": "macro_china_urban_unemployment",
            "source": "akshare:china_official:nbs",
            "date_col": "date",
            "value_col": "value",
        },
        {"key": "china_m2_yoy", "fetcher_name": "__dbnomics__NBS_M_A0D01_A0D0102", "source": "dbnomics:NBS/M_A0D01/A0D0102"},
        {
            "key": "china_social_financing",
            "fetcher_name": "macro_china_shrzgm",
            "source": "akshare:china_official:pboc",
            "date_col": "月份",
            "value_col": "社会融资规模增量",
        },
        {
            "key": "china_bank_financing",
            "fetcher_name": "macro_china_bank_financing",
            "source": "akshare:china_official:pboc",
            "date_col": "日期",
            "value_col": "最新值",
        },
        {"key": "china_central_bank_balance_sheet", "fetcher_name": "macro_china_central_bank_balance", "source": "akshare:china_official:pboc"},
        {"key": "china_bank_loan_growth", "fetcher_name": "macro_rmb_loan", "source": "akshare:china_official:pboc"},
        {"key": "china_real_estate_financing", "fetcher_name": "macro_china_real_estate", "source": "akshare:china_official:nbs"},
        {
            "key": "china_fixed_asset_investment_yoy",
            "fetcher_name": "macro_china_gdzctz",
            "source": "akshare:china_official:nbs",
            "date_col": "月份",
            "value_col": "同比增长",
        },
        {
            "key": "china_retail_sales_yoy",
            "fetcher_name": "macro_china_consumer_goods_retail",
            "source": "akshare:china_official:nbs",
            "date_col": "月份",
            "value_col": "同比增长",
        },
        {"key": "china_exports_yoy", "fetcher_name": "macro_china_exports_yoy", "source": "akshare:china_official:customs"},
        {"key": "china_trade_balance", "fetcher_name": "macro_china_trade_balance", "source": "akshare:china_official:customs"},
        {"key": "china_fx_reserves", "fetcher_name": "__dbnomics__IMF_IFS_RAXGFX_USD", "source": "dbnomics:IMF/IFS:RAXGFX_USD:CN"},
    ]
    for spec in china_specs:
        if not _want(str(spec["key"])):
            continue
        fetcher_name = str(spec.get("fetcher_name", ""))
        if fetcher_name.startswith("__dbnomics__"):
            # Hard-coded canonical DBnomics mappings (see AGENTS.md register).
            if fetcher_name == "__dbnomics__NBS_M_A0B01_A0B0101":
                results["series"][spec["key"]] = _dbnomics_fetch_series(
                    series_name=str(spec["key"]),
                    provider_code="NBS",
                    dataset_code="M_A0B01",
                    series_code="A0B0101",
                    start_date=start_date,
                    end_date=end_date,
                )
            elif fetcher_name == "__dbnomics__NBS_M_A0B02_A0B020C":
                results["series"][spec["key"]] = _dbnomics_fetch_series(
                    series_name=str(spec["key"]),
                    provider_code="NBS",
                    dataset_code="M_A0B02",
                    series_code="A0B020C",
                    start_date=start_date,
                    end_date=end_date,
                )
            elif fetcher_name == "__dbnomics__NBS_M_A0D01_A0D0102":
                results["series"][spec["key"]] = _dbnomics_fetch_series(
                    series_name=str(spec["key"]),
                    provider_code="NBS",
                    dataset_code="M_A0D01",
                    series_code="A0D0102",
                    start_date=start_date,
                    end_date=end_date,
                )
            elif fetcher_name == "__dbnomics__NBS_M_A01030G_A01030G01":
                base_payload = _dbnomics_fetch_series(
                    series_name=str(spec["key"]),
                    provider_code="NBS",
                    dataset_code="M_A01030G",
                    series_code="A01030G01",
                    start_date=start_date,
                    end_date=end_date,
                )
                results["series"][spec["key"]] = _rebase_index_payload(
                    base_payload,
                    series_name=str(spec["key"]),
                    source=str(spec["source"]),
                )
            elif fetcher_name == "__dbnomics__NBS_M_A010801_A01080101":
                base_payload = _dbnomics_fetch_series(
                    series_name=str(spec["key"]),
                    provider_code="NBS",
                    dataset_code="M_A010801",
                    series_code="A01080101",
                    start_date=start_date,
                    end_date=end_date,
                )
                results["series"][spec["key"]] = _rebase_index_payload(
                    base_payload,
                    series_name=str(spec["key"]),
                    source=str(spec["source"]),
                )
            elif fetcher_name == "__dbnomics__IMF_IFS_RAXGFX_USD":
                # IMF/IFS reserves proxy uses dimensions; fall back to DBnomics Python client.
                try:
                    import dbnomics  # type: ignore

                    df = dbnomics.fetch_series(
                        "IMF",
                        "IFS",
                        dimensions={"REF_AREA": ["CN"], "INDICATOR": ["RAXGFX_USD"]},
                        max_nb_series=5,
                    )
                    df = df[["period", "value"]].rename(columns={"period": "date"}).copy()
                    df["date"] = df["date"].astype(str)
                    df["value"] = pd.to_numeric(df["value"], errors="coerce")
                    df = df.dropna(subset=["date", "value"])
                    results["series"][spec["key"]] = _normalize_macro_series(
                        df,
                        series_name=str(spec["key"]),
                        source=str(spec["source"]),
                        start_date=start_date,
                        end_date=end_date,
                        date_col="date",
                        value_col="value",
                    )
                except Exception as exc:
                    results["series"][spec["key"]] = _macro_error_payload(
                        str(spec["key"]),
                        str(spec["source"]),
                        f"dbnomics fetch failed: {exc}",
                    )
            else:
                results["series"][spec["key"]] = _macro_error_payload(
                    str(spec["key"]),
                    str(spec["source"]),
                    f"dbnomics mapping not implemented: {fetcher_name}",
                )
        else:
            results["series"][spec["key"]] = _akshare_fetch_series(
                series_name=str(spec["key"]),
                fetcher_name=fetcher_name,
                source=str(spec["source"]),
                start_date=start_date,
                end_date=end_date,
                date_col=spec.get("date_col"),
                value_col=spec.get("value_col"),
            )

    # PBOC policy rate fallback: if benchmark-rate series is stale, use LPR 1Y as operational policy proxy.
    if _want("pboc_policy_rate") and _want("china_lpr_1y"):
        pb = results["series"].get("pboc_policy_rate")
        lpr = results["series"].get("china_lpr_1y")
        pb_dt = _payload_latest_date(pb)
        lpr_dt = _payload_latest_date(lpr)
        if lpr_dt and (pb_dt is None or lpr_dt > pb_dt):
            results["series"]["pboc_policy_rate"] = _clone_series_payload(
                lpr if isinstance(lpr, dict) else _macro_error_payload("china_lpr_1y", "akshare:china_official:pboc", "lpr unavailable"),
                series_name="pboc_policy_rate",
                source="alias:akshare:china_official:pboc:lpr1y",
            )

    results["snapshot_at"] = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    results["source_policy"] = {
        "version": MACRO_SOURCE_POLICY_VERSION,
        "china": ["akshare:china_official", "dbnomics:nbs", "dbnomics:imf_ifs_proxy"],
        "international": ["fred", "imf_datamapper", "world_bank", "dbnomics:eurostat", "akshare:us_macro_ism"],
        "manual_overrides": ["local:us_pmi_json"],
    }
    results["latest"] = {
        key: val.get("latest", {}).get("value") if isinstance(val, dict) and val.get("latest") else None
        for key, val in results["series"].items()
    }
    return results
