"""Legacy financial statement line items."""

import akshare as ak
import pandas as pd

from ..data_models import LineItem, MarketType
from .common import (
    _call_akshare,
    _format_output_date,
    _get_value_from_row,
    _kv_from_item_value_df,
    _safe_float_convert,
    _safe_numeric_with_cn_unit,
    detect_market,
    logger,
    normalize_ticker,
)


def search_line_items(
    ticker: str,
    period: str = "ttm",  # Original argument
    limit: int = 2,  # Fetch latest and previous period if possible
) -> list[LineItem]:
    """
    Fetch standard financial statement line items compatible with the original LineItem model.
    Calculates specific fields like working_capital, FCF from base statement data.
    Returns None for fields if underlying data is unavailable.

    Args:
        ticker: The ticker symbol.
        line_items: Ignored. Standard items matching LineItem model are calculated.
        end_date: Contextual date.
        period: Period type from original request (e.g., "ttm", "latest"). Affects output 'period' field.
        limit: Max number of periods to return (e.g., 1 for latest, 2 for latest+previous).

    Returns:
        List[LineItem]: List of LineItem objects matching original structure.
    """
    #TODO
    logger.warning("sockets still need to be supplemented")

    normalized_ticker = normalize_ticker(ticker)
    market = detect_market(normalized_ticker)
    logger.info(f"Getting financial statement data for {normalized_ticker} ({market.name})")

    results = []
    fetched_data = {}  # Store dataframes: {'balance': df, 'income': df, 'cashflow': df}
    report_dates = set()
    date_col_name = "报告日"  # Default for CN/HK sources

    try:
        # --- Fetch Raw Statement Data ---
        if market in [MarketType.CHINA_SZ, MarketType.CHINA_SH, MarketType.CHINA_BJ]:
            try:
                fetched_data["balance"] = _call_akshare(
                    ak.stock_financial_report_sina,
                    stock=f"{market.value}{normalized_ticker}", symbol="资产负债表"
                )
            except Exception as e:
                logger.warning(f"Failed CN Balance Sheet fetch: {e}")
            try:
                fetched_data["income"] = _call_akshare(
                    ak.stock_financial_report_sina,
                    stock=f"{market.value}{normalized_ticker}", symbol="利润表"
                )
            except Exception as e:
                logger.warning(f"Failed CN Income Statement fetch: {e}")
            try:
                fetched_data["cashflow"] = _call_akshare(
                    ak.stock_financial_report_sina,
                    stock=f"{market.value}{normalized_ticker}", symbol="现金流量表"
                )
            except Exception as e:
                logger.warning(f"Failed CN Cash Flow fetch: {e}")

        elif market == MarketType.HK:
            report_map = {
                "资产负债表": "balance",
                "利润表": "income",
                "现金流量表": "cashflow",
            }
            for report_name_cn, key in report_map.items():
                try:
                    fetched_data[key] = _call_akshare(
                        ak.stock_financial_hk_report_em,
                        stock=normalized_ticker, symbol=report_name_cn
                    )
                except Exception as e:
                    logger.warning(f"Failed HK {report_name_cn} fetch: {e}")

        elif market == MarketType.US:
            logger.warning(
                "US financial statement fetching via akshare is limited/unverified and likely won't populate LineItem fields."
            )
            # Placeholder - unlikely to succeed in populating LineItem fields as desired
            # Need validated method for ak.stock_us_fundamental or similar

        # --- Process Fetched Data ---
        # Identify common report dates (use income statement as primary source of dates)
        if "income" in fetched_data and not fetched_data["income"].empty:
            # Try common date column names
            possible_date_cols = [
                "报告日",
                "REPORT_DATE",
                "EndDate",
                "date",
            ]  # Add more if needed
            for col in possible_date_cols:
                if col in fetched_data["income"].columns:
                    date_col_name = col
                    report_dates.update(fetched_data["income"][date_col_name].astype(str).tolist())
                    logger.info(f"Using date column '{date_col_name}' for report periods.")
                    break
            if not report_dates:
                logger.warning("Could not identify a suitable date column in the income statement.")

        if not report_dates:
            logger.warning(
                f"No report dates found for {normalized_ticker}. Cannot extract line items."
            )
            sorted_dates = []
        else:
            sorted_dates = sorted(list(report_dates), reverse=True)

        processed_count = 0
        for report_date_str in sorted_dates:
            if processed_count >= limit:
                break

            balance_row = income_row = cashflow_row = pd.Series(dtype=object)

            # Find rows matching the date in each available statement DataFrame
            for stmt_key, df in fetched_data.items():
                if df is not None and not df.empty and date_col_name in df.columns:
                    # Ensure consistent date string comparison
                    try:
                        mask = df[date_col_name].astype(str) == report_date_str
                        if mask.sum() == 0:
                            mask = (
                                pd.to_datetime(df[date_col_name]).dt.strftime("%Y-%m-%d")
                                == report_date_str
                            )
                        if "STD_ITEM_NAME" in df.columns:
                            tmp = df[mask][["STD_ITEM_NAME", "AMOUNT"]].transpose()
                            row_series = tmp.rename(columns=tmp.iloc[0]).drop(index="STD_ITEM_NAME")
                        else:
                            row_series = df[mask]
                        if not row_series.empty:
                            if stmt_key == "balance":
                                balance_row = row_series.iloc[0]
                            elif stmt_key == "income":
                                income_row = row_series.iloc[0]
                            elif stmt_key == "cashflow":
                                cashflow_row = row_series.iloc[0]
                    except Exception as e_match:
                        logger.warning(
                            f"Error matching date {report_date_str} in {stmt_key}: {e_match}"
                        )

            # --- Extract & Calculate Required LineItem Fields ---
            # Column names below are examples based on CN reports - **VERIFY/ADJUST for HK/US sources**
            item_data = {}
            item_data["ticker"] = normalized_ticker
            item_data["report_period"] = _format_output_date(report_date_str)
            # Use original requested period string or sequence if multiple periods
            item_data["period"] = f"{period}_{processed_count}" if limit > 1 else period
            item_data["currency"] = (
                "USD" if market == MarketType.US else "HKD" if market == MarketType.HK else "CNY"
            )

            # Base items (handle potential missing rows with multiple candidate keys)
            def pick_first(row: pd.Series, keys: list[str]) -> float | None:
                for k in keys:
                    val = _get_value_from_row(row, k, _safe_float_convert)
                    if val is not None:
                        return val
                return None

            ni = pick_first(
                income_row,
                [
                    "净利润",
                    "归属于母公司股东的净利润",
                    "本公司拥有人应占利润",
                    "本公司股东应占利润",
                    "profit attributable to owners of the parent",
                    "net_income",
                ],
            )
            rev = pick_first(
                income_row,
                [
                    "营业总收入",
                    "营业收入",
                    "收入",
                    "收益",
                    "revenue",
                    "operating_revenue",
                ],
            )
            op = pick_first(
                income_row,
                [
                    "营业利润",
                    "经营利润",
                    "除税前利润",
                    "profit before tax",
                    "operating_profit",
                ],
            )

            ca = pick_first(balance_row, ["流动资产合计", "流动资产总额", "current_assets"])
            cl = pick_first(balance_row, ["流动负债合计", "流动负债总额", "current_liabilities"])

            cfo = pick_first(
                cashflow_row,
                [
                    "经营活动产生的现金流量净额",
                    "经营业务现金净额",
                    "经营活动所得现金净额",
                    "net cash generated from operating activities",
                    "operating_cash_flow",
                ],
            )
            dep_amort = pick_first(
                cashflow_row,
                [
                    "固定资产折旧、油气资产折耗、生产性生物资产折旧",
                    "减值及拨备",
                    "折旧及摊销",
                    "depreciation and amortisation",
                    "depreciation_and_amortization",
                ],
            )
            capex_paid = pick_first(
                cashflow_row,
                [
                    "购建固定资产、无形资产和其他长期资产所支付的现金",
                    "购建无形资产及其他资产",
                    "购买物业、厂房及设备",
                    "purchase of property, plant and equipment",
                    "capital_expenditure",
                ],
            )

            item_data["net_income"] = ni
            item_data["operating_revenue"] = rev
            item_data["operating_profit"] = op
            item_data["depreciation_and_amortization"] = dep_amort

            # Calculated items
            item_data["working_capital"] = (ca - cl) if ca is not None and cl is not None else None
            item_data["capital_expenditure"] = abs(capex_paid) if capex_paid is not None else None
            item_data["free_cash_flow"] = (
                (cfo - item_data["capital_expenditure"])
                if cfo is not None and item_data["capital_expenditure"] is not None
                else None
            )

            try:
                results.append(LineItem(**item_data))  # Pass the dict containing potential Nones
                processed_count += 1
            except Exception as model_error:
                logger.error(
                    f"Error creating LineItem model for {normalized_ticker} date {report_date_str}: {model_error}"
                )

    except Exception as e:
        logger.error(
            f"Error getting financial statements for {normalized_ticker}: {e}",
            exc_info=True,
        )

    # Enrich HK line items with analysis-indicator fields when report table extraction
    # yields partial rows (common with Eastmoney HK statement endpoint drift).
    if results and market == MarketType.HK:
        try:
            try:
                hk_ind_df = _call_akshare(
                    ak.stock_financial_hk_analysis_indicator_em,
                    symbol=normalized_ticker, indicator="报告期"
                )
            except Exception:
                hk_ind_df = _call_akshare(
                    ak.stock_financial_hk_analysis_indicator_em, symbol=normalized_ticker
                )
            if hk_ind_df is not None and not hk_ind_df.empty:
                hk_ind_df["REPORT_DATE"] = pd.to_datetime(hk_ind_df["REPORT_DATE"], errors="coerce")
                hk_ind_df = hk_ind_df.dropna(subset=["REPORT_DATE"]).sort_values(
                    "REPORT_DATE", ascending=False
                )
                try:
                    q_df = _call_akshare(
                        ak.stock_individual_basic_info_hk_xq, symbol=normalized_ticker
                    )
                    q_map = _kv_from_item_value_df(q_df)
                    shares = _safe_numeric_with_cn_unit(q_map.get("numtissh"))
                except Exception:
                    shares = None

                for idx, item in enumerate(results):
                    row = None
                    item_date = pd.to_datetime(item.report_period, errors="coerce")
                    if pd.notna(item_date):
                        same = hk_ind_df[
                            hk_ind_df["REPORT_DATE"].dt.strftime("%Y-%m-%d")
                            == item_date.strftime("%Y-%m-%d")
                        ]
                        if not same.empty:
                            row = same.iloc[0]
                    if row is None:
                        row = hk_ind_df.iloc[min(idx, len(hk_ind_df) - 1)]

                    patch = item.model_dump()
                    if patch.get("operating_revenue") is None:
                        patch["operating_revenue"] = _safe_float_convert(row.get("OPERATE_INCOME"))
                    if patch.get("net_income") is None:
                        patch["net_income"] = _safe_float_convert(row.get("HOLDER_PROFIT"))
                    if patch.get("operating_profit") is None:
                        patch["operating_profit"] = _safe_float_convert(row.get("GROSS_PROFIT"))
                    if patch.get("free_cash_flow") is None:
                        cfo_per_share = _safe_float_convert(row.get("PER_NETCASH_OPERATE"))
                        if cfo_per_share is not None and shares not in (None, 0):
                            patch["free_cash_flow"] = cfo_per_share * shares
                    results[idx] = LineItem(**patch)
        except Exception as enrich_e:
            logger.warning(
                "HK line-item enrichment failed for %s: %s",
                normalized_ticker,
                enrich_e,
            )

    # Fallback: when statement interfaces return empty, use analysis-indicator endpoints
    # to at least populate core line items (revenue/net_income/profit and key ratios).
    if not results:
        try:
            if market == MarketType.HK:
                try:
                    ind_df = _call_akshare(
                        ak.stock_financial_hk_analysis_indicator_em,
                        symbol=normalized_ticker, indicator="报告期"
                    )
                except Exception:
                    ind_df = _call_akshare(
                        ak.stock_financial_hk_analysis_indicator_em, symbol=normalized_ticker
                    )
                if ind_df is not None and not ind_df.empty:
                    ind_df["REPORT_DATE"] = pd.to_datetime(ind_df["REPORT_DATE"], errors="coerce")
                    ind_df = ind_df.dropna(subset=["REPORT_DATE"]).sort_values(
                        "REPORT_DATE", ascending=False
                    )
                    for i, (_, row) in enumerate(ind_df.head(max(limit, 1)).iterrows()):
                        revenue = _safe_float_convert(row.get("OPERATE_INCOME"))
                        net_income = _safe_float_convert(row.get("HOLDER_PROFIT"))
                        op_profit = _safe_float_convert(row.get("GROSS_PROFIT"))
                        cfo_per_share = _safe_float_convert(row.get("PER_NETCASH_OPERATE"))
                        shares = _safe_float_convert(row.get("EQUITY", None))
                        # Shares are not in indicator table; try quote basic info if available.
                        if shares is None:
                            try:
                                q_df = _call_akshare(
                                    ak.stock_individual_basic_info_hk_xq, symbol=normalized_ticker
                                )
                                q_map = _kv_from_item_value_df(q_df)
                                shares = _safe_numeric_with_cn_unit(q_map.get("numtissh"))
                            except Exception:
                                shares = None
                        ocf = (
                            cfo_per_share * shares
                            if cfo_per_share is not None and shares not in (None, 0)
                            else None
                        )
                        item_data = {
                            "ticker": normalized_ticker,
                            "report_period": _format_output_date(row.get("REPORT_DATE")),
                            "period": f"{period}_{i}" if limit > 1 else period,
                            "currency": "HKD",
                            "net_income": net_income,
                            "operating_revenue": revenue,
                            "operating_profit": op_profit,
                            "free_cash_flow": ocf,
                            "market": market,
                            "current_ratio": _safe_float_convert(row.get("CURRENT_RATIO")),
                            "debt_to_assets": _safe_float_convert(row.get("DEBT_ASSET_RATIO")),
                        }
                        results.append(LineItem(**item_data))
            elif market in [MarketType.CHINA_SZ, MarketType.CHINA_SH, MarketType.CHINA_BJ]:
                ind_df = _call_akshare(
                    ak.stock_financial_analysis_indicator, symbol=normalized_ticker, start_year="2020"
                )
                if ind_df is not None and not ind_df.empty:
                    ind_df["日期"] = pd.to_datetime(ind_df["日期"], errors="coerce")
                    ind_df = ind_df.dropna(subset=["日期"]).sort_values("日期", ascending=False)
                    for i, (_, row) in enumerate(ind_df.head(max(limit, 1)).iterrows()):
                        item_data = {
                            "ticker": normalized_ticker,
                            "report_period": _format_output_date(row.get("日期")),
                            "period": f"{period}_{i}" if limit > 1 else period,
                            "currency": "CNY",
                            "net_income": _safe_float_convert(row.get("扣除非经常性损益后的净利润(元)")),
                            "operating_profit": _safe_float_convert(row.get("主营业务利润(元)")),
                            "market": market,
                            "current_ratio": _safe_float_convert(row.get("流动比率")),
                            "quick_ratio": _safe_float_convert(row.get("速动比率")),
                        }
                        results.append(LineItem(**item_data))
            elif market == MarketType.US:
                try:
                    us_df = _call_akshare(
                        ak.stock_financial_us_analysis_indicator_em,
                        symbol=normalized_ticker, indicator="年报"
                    )
                except Exception:
                    us_df = _call_akshare(
                        ak.stock_financial_us_analysis_indicator_em, symbol=normalized_ticker
                    )
                if us_df is not None and not us_df.empty:
                    us_df["REPORT_DATE"] = pd.to_datetime(us_df["REPORT_DATE"], errors="coerce")
                    us_df = us_df.dropna(subset=["REPORT_DATE"]).sort_values(
                        "REPORT_DATE", ascending=False
                    )
                    for i, (_, row) in enumerate(us_df.head(max(limit, 1)).iterrows()):
                        item_data = {
                            "ticker": normalized_ticker,
                            "report_period": _format_output_date(row.get("REPORT_DATE")),
                            "period": f"{period}_{i}" if limit > 1 else period,
                            "currency": "USD",
                            "net_income": _safe_float_convert(row.get("PARENT_HOLDER_NETPROFIT")),
                            "operating_revenue": _safe_float_convert(row.get("OPERATE_INCOME")),
                            "market": market,
                            "current_ratio": _safe_float_convert(row.get("CURRENT_RATIO")),
                            "quick_ratio": _safe_float_convert(row.get("SPEED_RATIO")),
                        }
                        results.append(LineItem(**item_data))
        except Exception as fallback_e:
            logger.warning(
                "Indicator fallback for line items failed for %s: %s",
                normalized_ticker,
                fallback_e,
            )

    # Return based on the requested period logic (simplistic: just return what was found up to limit)
    # The period field inside LineItem indicates sequence if limit > 1
    return results
