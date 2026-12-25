"""Compatibility entry points. New studies use omnifinan.data and omnifinan.research."""

from typing import Any

from .data_models import CompanyNews as CompanyNews
from .data_models import FinancialMetrics as FinancialMetrics
from .data_models import InsiderTrade as InsiderTrade
from .data_models import IntegratedNewsEvent as IntegratedNewsEvent
from .data_models import LineItem as LineItem
from .data_models import MarketType as MarketType
from .data_models import Price as Price
from .legacy.common import AKSHARE_MAX_RETRIES as AKSHARE_MAX_RETRIES
from .legacy.common import AKSHARE_REQUEST_INTERVAL_SECONDS as AKSHARE_REQUEST_INTERVAL_SECONDS
from .legacy.common import _call_akshare as _call_akshare
from .legacy.common import _format_date as _format_date
from .legacy.common import _format_output_date as _format_output_date
from .legacy.common import _get_value_from_row as _get_value_from_row
from .legacy.common import _kv_from_item_value_df as _kv_from_item_value_df
from .legacy.common import _safe_float_convert as _safe_float_convert
from .legacy.common import _safe_int_convert as _safe_int_convert
from .legacy.common import _safe_numeric_with_cn_unit as _safe_numeric_with_cn_unit
from .legacy.common import detect_market as detect_market
from .legacy.common import logger as logger
from .legacy.common import normalize_ticker as normalize_ticker
from .legacy.disclosures import get_company_news as get_company_news
from .legacy.disclosures import get_insider_trades as get_insider_trades
from .legacy.disclosures import get_stock_news as get_stock_news
from .legacy.financials import get_financial_metrics as get_financial_metrics
from .legacy.financials import get_market_cap as get_market_cap
from .legacy.macro_catalog import collect_macro_indicators as _collect_macro_indicators
from .legacy.macro_reports import MACRO_DIMENSION_MAP as MACRO_DIMENSION_MAP
from .legacy.macro_reports import _macro_change as _macro_change
from .legacy.macro_reports import _macro_country_from_key as _macro_country_from_key
from .legacy.macro_reports import _macro_frequency as _macro_frequency
from .legacy.macro_reports import _macro_steps_for_frequency as _macro_steps_for_frequency
from .legacy.macro_reports import _macro_trend as _macro_trend
from .legacy.macro_reports import structure_macro_indicators as structure_macro_indicators
from .legacy.macro_series import MACRO_SOURCE_POLICY_VERSION as MACRO_SOURCE_POLICY_VERSION
from .legacy.macro_series import RETIRED_MACRO_SERIES_KEYS as RETIRED_MACRO_SERIES_KEYS
from .legacy.macro_series import _clone_series_payload as _clone_series_payload
from .legacy.macro_series import _coerce_macro_date_series as _coerce_macro_date_series
from .legacy.macro_series import (
    _derived_growth_from_level_payload as _derived_growth_from_level_payload,
)
from .legacy.macro_series import _disable_if_ancient as _disable_if_ancient
from .legacy.macro_series import _first_non_empty_payload as _first_non_empty_payload
from .legacy.macro_series import _fixed_unavailable_payload as _fixed_unavailable_payload
from .legacy.macro_series import _infer_date_and_value_columns as _infer_date_and_value_columns
from .legacy.macro_series import _macro_error_payload as _macro_error_payload
from .legacy.macro_series import _normalize_macro_series as _normalize_macro_series
from .legacy.macro_series import _payload_has_observations as _payload_has_observations
from .legacy.macro_series import _payload_latest_date as _payload_latest_date
from .legacy.macro_series import _rebase_index_payload as _rebase_index_payload
from .legacy.macro_sources import _akshare_fetch_series as _akshare_fetch_series
from .legacy.macro_sources import _dbnomics_fetch_series as _dbnomics_fetch_series
from .legacy.macro_sources import _extract_ism_table_rows as _extract_ism_table_rows
from .legacy.macro_sources import _fred_fetch_series as _fred_fetch_series
from .legacy.macro_sources import _get_fred_api_key as _get_fred_api_key
from .legacy.macro_sources import _imf_fetch_series as _imf_fetch_series
from .legacy.macro_sources import _ism_fetch_series as _ism_fetch_series
from .legacy.macro_sources import _load_us_pmi_local_series as _load_us_pmi_local_series
from .legacy.macro_sources import (
    _load_us_pmi_series_with_fallback as _load_us_pmi_series_with_fallback,
)
from .legacy.macro_sources import _mas_fetch_sg_10y_yield as _mas_fetch_sg_10y_yield
from .legacy.macro_sources import _parse_ism_month_label as _parse_ism_month_label
from .legacy.macro_sources import _world_bank_fetch_series as _world_bank_fetch_series
from .legacy.macro_sources import _yfinance_fetch_series as _yfinance_fetch_series
from .legacy.options import get_futures_option_chain as get_futures_option_chain
from .legacy.options import get_stock_option_chain as get_stock_option_chain
from .legacy.prices import (
    _apply_price_date_and_holiday_filters as _apply_price_date_and_holiday_filters,
)
from .legacy.prices import _finalize_price_volume_and_amount as _finalize_price_volume_and_amount
from .legacy.prices import _format_minute_datetime as _format_minute_datetime
from .legacy.prices import _holiday_filter_market_code as _holiday_filter_market_code
from .legacy.prices import _is_crypto_symbol as _is_crypto_symbol
from .legacy.prices import _normalize_interval as _normalize_interval
from .legacy.prices import _resample_intraday_prices as _resample_intraday_prices
from .legacy.prices import _standardize_price_columns as _standardize_price_columns
from .legacy.prices import _to_us_minute_symbol as _to_us_minute_symbol
from .legacy.prices import get_price_df as get_price_df
from .legacy.prices import get_prices as get_prices
from .legacy.prices import prices_to_df as prices_to_df
from .legacy.statements import (
    search_line_items as search_line_items,
)


def _get_company_news_raw(
    symbol: str,
    start_date: str | None = None,
    end_date: str | None = None,
    limit: int = 10,
) -> list[CompanyNews]:
    """Raw provider-level company news rows used internally by raw providers."""
    return get_stock_news(
        symbol=symbol,
        start_date=start_date,
        end_date=end_date,
        limit=limit,
    )


def get_macro_indicators(
    start_date: str | None = None,
    end_date: str | None = None,
    include_series: list[str] | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Fetch macro indicators with fixed source policy.

    Fixed sources:
    - China: AkShare wrappers for official China sources (NBS/PBOC/SAFE, etc.)
    - International: FRED / IMF / World Bank only
    """
    return _collect_macro_indicators(
        start_date=start_date,
        end_date=end_date,
        include_series=include_series,
        force=force,
        _akshare_fetch_series=_akshare_fetch_series,
        _dbnomics_fetch_series=_dbnomics_fetch_series,
        _fred_fetch_series=_fred_fetch_series,
        _load_us_pmi_series_with_fallback=_load_us_pmi_series_with_fallback,
        _mas_fetch_sg_10y_yield=_mas_fetch_sg_10y_yield,
        _world_bank_fetch_series=_world_bank_fetch_series,
        _yfinance_fetch_series=_yfinance_fetch_series,
    )


def get_macro_indicators_structured(
    start_date: str | None = None,
    end_date: str | None = None,
    force: bool = False,
) -> dict[str, Any]:
    raw = get_macro_indicators(start_date=start_date, end_date=end_date, force=force)
    return structure_macro_indicators(raw)
