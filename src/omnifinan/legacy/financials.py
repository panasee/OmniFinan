"""Legacy metrics and market capitalization across regional sources."""

from datetime import datetime
from typing import Any

import akshare as ak
import pandas as pd

from ..data_models import FinancialMetrics, MarketType
from .common import (
    _call_akshare,
    _format_output_date,
    _kv_from_item_value_df,
    _safe_numeric_with_cn_unit,
    detect_market,
    logger,
    normalize_ticker,
)
from .prices import get_prices


def get_financial_metrics(
    ticker: str,
    end_date: str | None = None,
    period: str = "ttm",  # Keep 'ttm' as original requested period type
    limit: int = 1,  # Fetch only the latest available snapshot consistent with original behavior
    *,
    manual_input: dict[str, Any] | None = None,
    force: bool = False,
) -> list[FinancialMetrics]:
    """
    Fetch available financial metrics compatible with the original FinancialMetrics model.
    Many detailed metrics (ROE, Margins, Growth, etc.) will be None for US/HK markets
    as they are not readily available via simple akshare functions.

    Args:
        ticker: The ticker symbol.
        end_date: Contextual date, sets 'report_period' if provided.
        period: Period type (e.g., "ttm"). Primarily affects 'period' field in output.
        limit: Max number of results (typically 1 for latest snapshot).
        manual_input: Optional manual input for ticker info that can not be fetched (will skip fetching process)
            {
                "ticker": normalized_ticker,
                "report_period": end_date if end_date else datetime.now().strftime("%Y-%m-%d"),
                "period": period,
                "currency": "USD"
                if market == MarketType.US
                else "HKD"
                if market == MarketType.HK
                else "CNY",
                "market": market,
                "market_cap": None,
                "price_to_earnings_ratio": None,
                "price_to_book_ratio": None,
                "price_to_sales_ratio": None,
                "return_on_equity": None,
                "net_margin": None,
                "operating_margin": None,
                "revenue_growth": None,
                "earnings_growth": None,
                "book_value_growth": None,
                "current_ratio": None,
                "debt_to_equity": None,  # Note: CN indicator is Debt/Assets
                "free_cash_flow_per_share": None,  # Requires complex calculation
                "earnings_per_share": None,
            }


    Returns:
        List[FinancialMetrics]: List containing FinancialMetrics object(s) matching original structure.
    """
    #TODO
    logger.warning("sockets still need to be supplemented")

    # This function fetches directly from providers and does not use UnifiedDataService cache.
    # Keep `force` for API compatibility with service-level refresh control.
    _ = force
    if manual_input is not None:
        metric_data = manual_input

    else:
        normalized_ticker = normalize_ticker(ticker)
        market = detect_market(normalized_ticker)
        logger.info(f"Getting financial metrics for {normalized_ticker} ({market.name})...")

        # Initialize all fields from the original model with None or defaults
        metric_data = {
            "ticker": normalized_ticker,
            "report_period": end_date if end_date else datetime.now().strftime("%Y-%m-%d"),
            "period": period,
            "currency": "USD"
            if market == MarketType.US
            else "HKD"
            if market == MarketType.HK
            else "CNY",
            "market": market,
            "market_cap": None,
            "price_to_earnings_ratio": None,
            "price_to_book_ratio": None,
            "price_to_sales_ratio": None,
            "return_on_equity": None,
            "net_margin": None,
            "operating_margin": None,
            "revenue_growth": None,
            "earnings_growth": None,
            "book_value_growth": None,
            "current_ratio": None,
            "debt_to_equity": None,  # Note: CN indicator is Debt/Assets
            "free_cash_flow_per_share": None,  # Requires complex calculation
            "earnings_per_share": None,
        }

        try:
            # --- Fetch Base Data ---
            quote_map: dict[str, Any] = {}
            indicator_data = pd.Series(dtype=object)
            hk_indicator_data = pd.Series(dtype=object)
            us_indicator_data = pd.Series(dtype=object)
            calculated_market_cap = None

            if market == MarketType.US:
                # US quote data should not depend on AkShare Xueqiu endpoint.
                try:
                    from ..data.providers.yahoo_adapter import get_default_yahoo_adapter

                    snapshot = get_default_yahoo_adapter().get_quote_snapshot(normalized_ticker)
                    quote_map = {
                        "market_cap": snapshot.get("market_cap"),
                        "total_shares": snapshot.get("total_shares"),
                        "pe_ratio": snapshot.get("trailing_pe"),
                        "pettm": snapshot.get("trailing_pe"),
                        "price_to_book_ratio": snapshot.get("price_to_book_ratio"),
                        "price_to_sales_ratio": snapshot.get("price_to_sales_ratio"),
                    }
                except Exception as e_quote:
                    logger.warning(
                        "US yfinance quote fetch failed for %s; continue with indicator-only fallback. err=%s",
                        normalized_ticker,
                        e_quote,
                    )
                try:
                    us_ind_df = _call_akshare(
                        ak.stock_financial_us_analysis_indicator_em,
                        symbol=normalized_ticker,
                        indicator="年报",
                    )
                except Exception:
                    us_ind_df = _call_akshare(
                        ak.stock_financial_us_analysis_indicator_em, symbol=normalized_ticker
                    )
                if us_ind_df is not None and not us_ind_df.empty:
                    date_col = (
                        "REPORT_DATE"
                        if "REPORT_DATE" in us_ind_df.columns
                        else ("STD_REPORT_DATE" if "STD_REPORT_DATE" in us_ind_df.columns else None)
                    )
                    if date_col is not None:
                        us_ind_df[date_col] = pd.to_datetime(us_ind_df[date_col], errors="coerce")
                        us_ind_df = us_ind_df.dropna(subset=[date_col]).sort_values(
                            date_col, ascending=False
                        )
                    us_indicator_data = us_ind_df.iloc[0]
            elif market == MarketType.HK:
                try:
                    q_df = _call_akshare(
                        ak.stock_individual_basic_info_hk_xq, symbol=normalized_ticker
                    )
                    if not q_df.empty:
                        quote_map = _kv_from_item_value_df(q_df)
                    else:
                        logger.warning(f"Could not fetch HK quote data for {normalized_ticker}")
                except Exception as e_quote:
                    logger.warning(
                        "HK quote fetch failed for %s; continue with indicator-only fallback. err=%s",
                        normalized_ticker,
                        e_quote,
                    )
                try:
                    hk_ind_df = _call_akshare(
                        ak.stock_financial_hk_analysis_indicator_em,
                        symbol=normalized_ticker,
                        indicator="报告期",
                    )
                except Exception:
                    hk_ind_df = _call_akshare(
                        ak.stock_financial_hk_analysis_indicator_em, symbol=normalized_ticker
                    )
                if hk_ind_df is not None and not hk_ind_df.empty:
                    date_col = (
                        "REPORT_DATE"
                        if "REPORT_DATE" in hk_ind_df.columns
                        else ("STD_REPORT_DATE" if "STD_REPORT_DATE" in hk_ind_df.columns else None)
                    )
                    if date_col is not None:
                        hk_ind_df[date_col] = pd.to_datetime(hk_ind_df[date_col], errors="coerce")
                        hk_ind_df = hk_ind_df.dropna(subset=[date_col]).sort_values(
                            date_col, ascending=False
                        )
                    hk_indicator_data = hk_ind_df.iloc[0]
            else:  # MarketType.CHINA
                # Calculate Market Cap
                latest_price = None
                prices = get_prices(normalized_ticker, end_date=datetime.now().strftime("%Y-%m-%d"))
                if prices:
                    latest_price = prices[-1].close

                total_shares = None
                try:
                    info_df = _call_akshare(
                        ak.stock_individual_info_em, symbol=normalized_ticker, timeout=20
                    )
                    total_shares_series = info_df[
                        info_df["item"].astype(str).str.contains("总股本|股本", regex=True, na=False)
                    ]["value"]
                    if not total_shares_series.empty:
                        value_str = total_shares_series.iloc[0]
                        total_shares = _safe_numeric_with_cn_unit(value_str)
                except Exception as e_info:
                    logger.warning(
                        f"Failed getting CN total shares for {normalized_ticker}: {e_info}"
                    )

                if latest_price is not None and total_shares is not None:
                    calculated_market_cap = latest_price * total_shares

                # Fetch Indicators
                try:
                    current_year = datetime.now().year
                    ind_df = _call_akshare(
                        ak.stock_financial_analysis_indicator,
                        symbol=normalized_ticker, start_year=str(current_year - 1)
                    )
                    if not ind_df.empty:
                        date_col = "日期" if "日期" in ind_df.columns else None
                        if date_col is None:
                            possible_dates = [
                                c for c in ind_df.columns if "日期" in str(c) or "date" in str(c).lower()
                            ]
                            date_col = possible_dates[0] if possible_dates else None
                        if date_col is not None:
                            ind_df[date_col] = pd.to_datetime(ind_df[date_col], errors="coerce")
                            ind_df = ind_df.dropna(subset=[date_col]).sort_values(date_col, ascending=False)
                        indicator_data = ind_df.iloc[0]
                except Exception as e_ind:
                    logger.warning(
                        f"Failed fetching CN financial indicators for {normalized_ticker}: {e_ind}"
                    )

            # --- Populate metric_data using fetched info ---

            # Market Cap
            if market == MarketType.US:
                metric_data["market_cap"] = (
                    _safe_numeric_with_cn_unit(quote_map.get("market_capital"))
                    or _safe_numeric_with_cn_unit(quote_map.get("market_cap"))
                    or _safe_numeric_with_cn_unit(quote_map.get("总市值"))
                )
                if metric_data["market_cap"] is None:
                    us_shares = (
                        _safe_numeric_with_cn_unit(quote_map.get("total_shares"))
                        or _safe_numeric_with_cn_unit(quote_map.get("actual_issue_total_shares_num"))
                    )
                    latest_price = None
                    prices = get_prices(normalized_ticker, end_date=datetime.now().strftime("%Y-%m-%d"))
                    if prices:
                        latest_price = prices[-1].close
                    if latest_price is not None and us_shares is not None:
                        metric_data["market_cap"] = latest_price * us_shares
            elif market == MarketType.HK:
                metric_data["market_cap"] = (
                    _safe_numeric_with_cn_unit(quote_map.get("market_value"))
                    or _safe_numeric_with_cn_unit(quote_map.get("总市值"))
                )
                if metric_data["market_cap"] is None:
                    hk_shares = (
                        _safe_numeric_with_cn_unit(quote_map.get("numtissh"))
                        or _safe_numeric_with_cn_unit(quote_map.get("总股本"))
                    )
                    latest_price = None
                    prices = get_prices(normalized_ticker, end_date=datetime.now().strftime("%Y-%m-%d"))
                    if prices:
                        latest_price = prices[-1].close
                    if latest_price is not None and hk_shares is not None:
                        metric_data["market_cap"] = latest_price * hk_shares
            else:  # CN
                metric_data["market_cap"] = calculated_market_cap  # Already calculated

            # PE Ratio
            if market == MarketType.US or market == MarketType.HK:
                metric_data["price_to_earnings_ratio"] = _safe_numeric_with_cn_unit(
                    quote_map.get("pe_ratio")
                ) or _safe_numeric_with_cn_unit(
                    quote_map.get("市盈率(TTM)")
                ) or _safe_numeric_with_cn_unit(
                    quote_map.get("pettm")
                )
                if market == MarketType.US:
                    metric_data["price_to_book_ratio"] = _safe_numeric_with_cn_unit(
                        quote_map.get("price_to_book_ratio")
                    )
                    metric_data["price_to_sales_ratio"] = _safe_numeric_with_cn_unit(
                        quote_map.get("price_to_sales_ratio")
                    )
            elif not indicator_data.empty:  # CN from indicators
                metric_data["price_to_earnings_ratio"] = _safe_numeric_with_cn_unit(indicator_data.get("市盈率PE(TTM)"))

            # PB Ratio (Only available from CN indicators in this setup)
            if (
                market in [MarketType.CHINA_SZ, MarketType.CHINA_SH, MarketType.CHINA_BJ]
                and not indicator_data.empty
            ):
                metric_data["price_to_book_ratio"] = _safe_numeric_with_cn_unit(indicator_data.get("市净率PB(MRQ)"))

            # Update report_period if CN indicators provided a date
            if (
                market in [MarketType.CHINA_SZ, MarketType.CHINA_SH, MarketType.CHINA_BJ]
                and not indicator_data.empty
            ):
                indicator_date_key = "日期"
                if indicator_date_key not in indicator_data.index:
                    possible_dates = [
                        c for c in indicator_data.index if "日期" in str(c) or "date" in str(c).lower()
                    ]
                    if possible_dates:
                        indicator_date_key = possible_dates[0]
                indicator_date = _format_output_date(indicator_data.get(indicator_date_key))
                if indicator_date:
                    metric_data["report_period"] = indicator_date

            # CN Specific Metrics from Indicators
            if (
                market in [MarketType.CHINA_SZ, MarketType.CHINA_SH, MarketType.CHINA_BJ]
                and not indicator_data.empty
            ):

                def _parse_indicator(key, is_percent=False, default=None):
                    val = indicator_data.get(key)
                    if pd.isna(val) or val == "-":
                        return default
                    try:
                        num_val = float(val)
                        return num_val / 100.0 if is_percent else num_val
                    except ValueError:
                        return default

                metric_data["return_on_equity"] = _parse_indicator("净资产收益率(%)", is_percent=True)
                if metric_data["return_on_equity"] is None:
                    metric_data["return_on_equity"] = _parse_indicator(
                        "加权净资产收益率(%)", is_percent=True
                    )
                metric_data["net_margin"] = _parse_indicator("销售净利率(%)", is_percent=True)
                metric_data["operating_margin"] = _parse_indicator("营业利润率(%)", is_percent=True)
                metric_data["revenue_growth"] = _parse_indicator("主营业务收入增长率(%)", is_percent=True)
                metric_data["earnings_growth"] = _parse_indicator("净利润增长率(%)", is_percent=True)
                metric_data["current_ratio"] = _parse_indicator("流动比率")
                metric_data["quick_ratio"] = _parse_indicator("速动比率")
                metric_data["cash_ratio"] = _parse_indicator("现金比率(%)", is_percent=True)
                metric_data["return_on_assets"] = _parse_indicator("总资产净利润率(%)", is_percent=True)
                metric_data["debt_to_equity"] = _parse_indicator("负债与所有者权益比率(%)", is_percent=True)
                metric_data["debt_to_assets"] = _parse_indicator("资产负债率(%)", is_percent=True)
                if metric_data["debt_to_equity"] is None and metric_data["debt_to_assets"] is not None:
                    if metric_data["debt_to_assets"] < 1:
                        metric_data["debt_to_equity"] = metric_data["debt_to_assets"] / (
                            1.0 - metric_data["debt_to_assets"]
                        )
                metric_data["earnings_per_share"] = _parse_indicator("摊薄每股收益(元)")
                if metric_data["earnings_per_share"] is None:
                    metric_data["earnings_per_share"] = _parse_indicator("加权每股收益(元)")
                metric_data["book_value_per_share"] = _parse_indicator("每股净资产_调整后(元)")
                if metric_data["book_value_per_share"] is None:
                    metric_data["book_value_per_share"] = _parse_indicator("每股净资产_调整前(元)")
                metric_data["operating_profit"] = _parse_indicator("主营业务利润(元)")
                metric_data["net_income"] = _parse_indicator("扣除非经常性损益后的净利润(元)")
                if metric_data["net_income"] is None:
                    metric_data["net_income"] = _parse_indicator("主营业务利润(元)")

            # US detailed metrics from Eastmoney analysis indicators
            if market == MarketType.US and not us_indicator_data.empty:

                def _parse_us_indicator(key, is_percent=False, default=None):
                    val = us_indicator_data.get(key)
                    if pd.isna(val) or val == "-":
                        return default
                    try:
                        num_val = float(val)
                        return num_val / 100.0 if is_percent else num_val
                    except ValueError:
                        return default

                us_report_period = _format_output_date(us_indicator_data.get("REPORT_DATE"))
                if us_report_period:
                    metric_data["report_period"] = us_report_period
                us_currency = us_indicator_data.get("CURRENCY_ABBR")
                if isinstance(us_currency, str) and us_currency.strip():
                    metric_data["currency"] = us_currency.strip()

                metric_data["operating_revenue"] = _parse_us_indicator("OPERATE_INCOME")
                metric_data["net_income"] = _parse_us_indicator("PARENT_HOLDER_NETPROFIT")
                metric_data["gross_margin"] = _parse_us_indicator("GROSS_PROFIT_RATIO", is_percent=True)
                metric_data["net_margin"] = _parse_us_indicator("NET_PROFIT_RATIO", is_percent=True)
                metric_data["return_on_equity"] = _parse_us_indicator("ROE_AVG", is_percent=True)
                if metric_data["return_on_equity"] is None:
                    metric_data["return_on_equity"] = _parse_us_indicator("ROE", is_percent=True)
                metric_data["return_on_assets"] = _parse_us_indicator("ROA", is_percent=True)
                metric_data["current_ratio"] = _parse_us_indicator("CURRENT_RATIO")
                metric_data["quick_ratio"] = _parse_us_indicator("SPEED_RATIO")
                metric_data["operating_cash_flow_ratio"] = _parse_us_indicator("OCF_LIQDEBT")
                metric_data["revenue_growth"] = _parse_us_indicator("OPERATE_INCOME_YOY", is_percent=True)
                metric_data["earnings_growth"] = _parse_us_indicator(
                    "PARENT_HOLDER_NETPROFIT_YOY", is_percent=True
                )
                metric_data["earnings_per_share"] = _parse_us_indicator("DILUTED_EPS")
                if metric_data["earnings_per_share"] is None:
                    metric_data["earnings_per_share"] = _parse_us_indicator("BASIC_EPS")

                debt_to_assets = _parse_us_indicator("DEBT_ASSET_RATIO", is_percent=True)
                metric_data["debt_to_assets"] = debt_to_assets
                if debt_to_assets is not None and debt_to_assets < 1:
                    metric_data["debt_to_equity"] = debt_to_assets / (1.0 - debt_to_assets)

                if (
                    metric_data["market_cap"] is not None
                    and metric_data["price_to_earnings_ratio"] is None
                    and metric_data["net_income"] not in (None, 0)
                ):
                    metric_data["price_to_earnings_ratio"] = (
                        metric_data["market_cap"] / metric_data["net_income"]
                    )
                if (
                    metric_data["market_cap"] is not None
                    and metric_data["price_to_sales_ratio"] is None
                    and metric_data["operating_revenue"] not in (None, 0)
                ):
                    metric_data["price_to_sales_ratio"] = (
                        metric_data["market_cap"] / metric_data["operating_revenue"]
                    )

            # HK detailed metrics from Eastmoney analysis indicators
            if market == MarketType.HK and not hk_indicator_data.empty:

                def _parse_hk_indicator(key, is_percent=False, default=None):
                    val = hk_indicator_data.get(key)
                    if pd.isna(val) or val == "-":
                        return default
                    try:
                        num_val = float(val)
                        return num_val / 100.0 if is_percent else num_val
                    except ValueError:
                        return default

                hk_report_period = _format_output_date(hk_indicator_data.get("REPORT_DATE"))
                if hk_report_period:
                    metric_data["report_period"] = hk_report_period
                hk_currency = hk_indicator_data.get("CURRENCY")
                if isinstance(hk_currency, str) and hk_currency.strip():
                    metric_data["currency"] = hk_currency.strip()

                metric_data["operating_revenue"] = _parse_hk_indicator("OPERATE_INCOME")
                metric_data["net_income"] = _parse_hk_indicator("HOLDER_PROFIT")
                metric_data["operating_profit"] = _parse_hk_indicator("GROSS_PROFIT")
                metric_data["gross_margin"] = _parse_hk_indicator("GROSS_PROFIT_RATIO", is_percent=True)
                metric_data["net_margin"] = _parse_hk_indicator("NET_PROFIT_RATIO", is_percent=True)
                metric_data["return_on_equity"] = _parse_hk_indicator("ROE_AVG", is_percent=True)
                metric_data["return_on_assets"] = _parse_hk_indicator("ROA", is_percent=True)
                metric_data["current_ratio"] = _parse_hk_indicator("CURRENT_RATIO")
                metric_data["revenue_growth"] = _parse_hk_indicator("OPERATE_INCOME_YOY", is_percent=True)
                metric_data["earnings_growth"] = _parse_hk_indicator("HOLDER_PROFIT_YOY", is_percent=True)
                metric_data["earnings_per_share"] = _parse_hk_indicator("DILUTED_EPS")
                if metric_data["earnings_per_share"] is None:
                    metric_data["earnings_per_share"] = _parse_hk_indicator("BASIC_EPS")
                metric_data["book_value_per_share"] = _parse_hk_indicator("BPS")

                debt_to_assets = _parse_hk_indicator("DEBT_ASSET_RATIO", is_percent=True)
                metric_data["debt_to_assets"] = debt_to_assets
                if debt_to_assets is not None and debt_to_assets < 1:
                    metric_data["debt_to_equity"] = debt_to_assets / (1.0 - debt_to_assets)

                if metric_data["market_cap"] is not None:
                    if (
                        metric_data["price_to_earnings_ratio"] is None
                        and metric_data["net_income"] not in (None, 0)
                    ):
                        metric_data["price_to_earnings_ratio"] = (
                            metric_data["market_cap"] / metric_data["net_income"]
                        )
                    if (
                        metric_data["price_to_sales_ratio"] is None
                        and metric_data["operating_revenue"] not in (None, 0)
                    ):
                        metric_data["price_to_sales_ratio"] = (
                            metric_data["market_cap"] / metric_data["operating_revenue"]
                        )
                    shares = (
                        _safe_numeric_with_cn_unit(quote_map.get("numtissh"))
                        or _safe_numeric_with_cn_unit(quote_map.get("总股本"))
                    )
                    if shares not in (None, 0) and metric_data["book_value_per_share"] not in (None, 0):
                        est_equity = metric_data["book_value_per_share"] * shares
                        if est_equity not in (None, 0):
                            metric_data["price_to_book_ratio"] = metric_data["market_cap"] / est_equity

            # Log if detailed metrics are missing for US/HK
            if market == MarketType.US or market == MarketType.HK:
                if (
                    metric_data.get("return_on_equity") is None
                    and metric_data.get("net_margin") is None
                    and metric_data.get("current_ratio") is None
                ):
                    logger.warning(
                        "Detailed financial metrics missing for %s; AkShare source returned limited fields.",
                        market.name,
                    )

        except Exception as e:
            logger.error(
                f"Error getting financial metrics for {normalized_ticker}: {e}",
                exc_info=True,
            )

    metrics = FinancialMetrics(**metric_data)
    # Keep return type stable for all callers and support historical `limit` usage.
    # Current data source yields one snapshot, so we return a single-item list.
    return [metrics]


def get_market_cap(
    ticker: str,
    end_date: str | None = None,
    manual_input: dict[str, Any] | None = None,
) -> float | None:
    """
    Fetch the latest market cap compatible with original expectation (float or potentially None).

    Args:
        ticker: The ticker symbol.
        end_date: Kept for interface consistency, ignored otherwise.

    Returns:
        Optional[float]: The market cap value, or None if unavailable.
    """
    # This function's logic from the previous refactoring already returns Optional[float]
    # and uses the specific quote functions or calculation, which is suitable.
    # No major changes needed here, just ensure it matches the previous logic.
    if manual_input is not None:
        return manual_input.get("market_cap", None)

    # TODO: auto-retrieval currently unavailable
    normalized_ticker = normalize_ticker(ticker)
    market = detect_market(normalized_ticker)
    logger.info(f"Fetching latest market cap for {normalized_ticker} ({market.name})...")

    market_cap = None
    try:
        if market == MarketType.US:
            quote_map: dict[str, Any] = {}
            try:
                from ..data.providers.yahoo_adapter import get_default_yahoo_adapter

                snapshot = get_default_yahoo_adapter().get_quote_snapshot(normalized_ticker)
                quote_map = {
                    "market_cap": snapshot.get("market_cap"),
                    "total_shares": snapshot.get("total_shares"),
                }
            except Exception as e_quote:
                logger.warning(
                    "US yfinance quote fetch failed for %s while getting market cap: %s",
                    normalized_ticker,
                    e_quote,
                )

            market_cap = _safe_numeric_with_cn_unit(quote_map.get("market_cap"))
            if market_cap is None:
                latest_price = None
                prices_list = get_prices(normalized_ticker, end_date=end_date)
                if prices_list:
                    latest_price = prices_list[-1].close
                shares = _safe_numeric_with_cn_unit(quote_map.get("total_shares"))
                if latest_price is not None and shares is not None:
                    market_cap = latest_price * shares

        elif market == MarketType.HK:
            quote_df = _call_akshare(ak.stock_individual_basic_info_hk_xq, symbol=normalized_ticker)
            quote_map = _kv_from_item_value_df(quote_df)
            market_cap = (
                _safe_numeric_with_cn_unit(quote_map.get("market_value"))
                or _safe_numeric_with_cn_unit(quote_map.get("总市值"))
            )
            if market_cap is None:
                latest_price = None
                prices_list = get_prices(normalized_ticker, end_date=end_date)
                if prices_list:
                    latest_price = prices_list[-1].close
                shares = (
                    _safe_numeric_with_cn_unit(quote_map.get("numtissh"))
                    or _safe_numeric_with_cn_unit(quote_map.get("总股本"))
                )
                if latest_price is not None and shares is not None:
                    market_cap = latest_price * shares

        else:  # MarketType.CHINA
            latest_price = None
            prices_list = get_prices(normalized_ticker, end_date=end_date)
            if prices_list:
                latest_price = prices_list[-1].close
            else:
                logger.warning(
                    f"Could not get latest price for CN {normalized_ticker} for market cap calc."
                )

            total_shares = None
            try:
                info_df = _call_akshare(ak.stock_individual_info_em, symbol=normalized_ticker)
                total_shares_series = info_df[
                    info_df["item"].astype(str).str.contains("总股本|股本", regex=True, na=False)
                ]["value"]
                if not total_shares_series.empty:
                    value_str = total_shares_series.iloc[0]
                    total_shares = _safe_numeric_with_cn_unit(value_str)
                else:
                    logger.warning(f"Could not find total shares in info for CN {normalized_ticker}")
            except Exception as e_info:
                logger.warning(f"Failed to get total shares for CN {normalized_ticker}: {e_info}")

            if (
                latest_price is not None
                and total_shares is not None
                and latest_price > 0
                and total_shares > 0
            ):
                market_cap = latest_price * total_shares
            else:
                logger.warning(
                    f"Could not calculate market cap for CN {normalized_ticker}. Price: {latest_price}, Shares: {total_shares}"
                )

        if market_cap is not None:
            logger.info(f"Market cap for {normalized_ticker}: {market_cap}")
        else:
            logger.warning(f"Market cap for {normalized_ticker} is unavailable.")
        return market_cap

    except Exception as e:
        logger.error(f"Error getting market cap for {normalized_ticker}: {e}", exc_info=True)
        return None
