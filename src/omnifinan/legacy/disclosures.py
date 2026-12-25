"""Legacy insider disclosures, issuer news and local aggregation."""

from datetime import datetime

import akshare as ak
import pandas as pd

from ..data_models import CompanyNews, InsiderTrade, IntegratedNewsEvent, MarketType
from .common import (
    _call_akshare,
    _format_output_date,
    _get_value_from_row,
    _safe_float_convert,
    detect_market,
    logger,
    normalize_ticker,
)


# TODO: no insider trades info now
def get_insider_trades(
    ticker: str,
    end_date: str | None = None,
    start_date: str | None = None,
    limit: int = 1000,
) -> list[InsiderTrade]:
    """
    Fetch insider trades compatible with the original InsiderTrade model.
    Only implemented for US market via akshare. Returns empty list for CN/HK.

    Args:
        ticker: The ticker symbol.
        end_date: End date filter ("YYYY-MM-DD").
        start_date: Start date filter ("YYYY-MM-DD").
        limit: Maximum number of results.

    Returns:
        List[InsiderTrade]: List of insider trade objects matching original structure.
    """
    normalized_ticker = normalize_ticker(ticker)
    market = detect_market(normalized_ticker)
    trades = []

    if market != MarketType.US:
        logger.info(
            f"Insider trade data is not currently available via akshare for market: {market.name}"
        )
        return []

    logger.info(f"Getting US insider trades for {normalized_ticker}...")
    try:
        if not hasattr(ak, "stock_us_insider_trade"):
            logger.warning(
                "AkShare function stock_us_insider_trade is unavailable in current version."
            )
            return []
        # **VERIFY** column names from ak.stock_us_insider_trade output
        df = _call_akshare(ak.stock_us_insider_trade, symbol=normalized_ticker)

        if df is None or df.empty:
            logger.warning(f"No insider trade data found for {normalized_ticker}")
            return []

        # --- Manual Date Filtering & Limit ---
        date_col = "浜ゆ槗鏃ユ湡"  # Verify name
        if date_col in df.columns:
            try:
                df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
                df = df.dropna(subset=[date_col])
                df = df.sort_values(by=date_col, ascending=False)
                if start_date:
                    start_dt = pd.to_datetime(start_date)
                    df = df[df[date_col].dt.date >= start_dt.date()]
                if end_date:
                    end_dt = pd.to_datetime(end_date)
                    df = df[df[date_col].dt.date <= end_dt.date()]
            except Exception as date_e:
                logger.warning(f"Could not perform date filtering on insider trades: {date_e}")
        else:
            logger.warning(f"Date column '{date_col}' not found for insider trades.")

        df = df.head(limit)

        # Convert DataFrame rows to InsiderTrade objects
        for _, row in df.iterrows():
            filing_date = _get_value_from_row(row, date_col, _format_output_date)
            trade_data = InsiderTrade(
                ticker=normalized_ticker,
                issuer=None,
                name=_get_value_from_row(row, "内部人名称", str, default=None),
                title=_get_value_from_row(row, "职务", str, default=None),
                is_board_director=None,
                transaction_date=filing_date,
                transaction_shares=_get_value_from_row(row, "交易股数", _safe_float_convert),
                transaction_price_per_share=_get_value_from_row(row, "交易价格", _safe_float_convert),
                transaction_value=None,
                shares_owned_before_transaction=None,
                shares_owned_after_transaction=_get_value_from_row(row, "持有股数", _safe_float_convert),
                security_title=None,
                filing_date=filing_date or datetime.now().strftime("%Y-%m-%d"),
            )
            trades.append(trade_data)

        logger.info(
            f"Successfully fetched {len(trades)} insider trade records for {normalized_ticker}"
        )

    except Exception as e:
        logger.error(f"Error getting insider trades for {normalized_ticker}: {e}", exc_info=True)
        return []

    return trades


def get_stock_news(
    symbol: str,
    start_date: str | None = None,
    end_date: str | None = None,
    limit: int = 10,
) -> list[CompanyNews]:
    """Fetch and normalize company news for a symbol."""
    from ..data.symbols import is_crypto_ticker

    market = detect_market(symbol)
    limit = max(1, min(limit, 100))

    # For crypto tickers, extract base symbol for AkShare news search.
    # AkShare stock_news_em uses keyword matching, so "BTC" works but
    # "BTC-USDT" does not.
    search_symbol = symbol
    if is_crypto_ticker(symbol):
        for sep in ("-", "/"):
            if sep in symbol:
                search_symbol = symbol.split(sep, 1)[0]
                break

    try:
        news_df = _call_akshare(ak.stock_news_em, symbol=search_symbol)
    except Exception as e:
        logger.error("Error fetching news for %s: %s", symbol, e, exc_info=True)
        return []

    if news_df is None or news_df.empty:
        return []

    # Normalize common column names from AkShare.
    col_map = {}
    for col in news_df.columns:
        col_str = str(col)
        if "标题" in col_str:
            col_map[col] = "title"
        elif "发布时间" in col_str or "时间" in col_str:
            col_map[col] = "date"
        elif "来源" in col_str:
            col_map[col] = "source"
        elif "链接" in col_str:
            col_map[col] = "url"
        elif "关键词" in col_str:
            col_map[col] = "keyword"
        elif "内容" in col_str:
            col_map[col] = "content"

    df = news_df.rename(columns=col_map)
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df = df.dropna(subset=["date"]).sort_values("date", ascending=False)

    if start_date and "date" in df.columns:
        start_dt = pd.to_datetime(start_date, errors="coerce")
        if pd.notna(start_dt):
            df = df[df["date"] >= start_dt]
    if end_date and "date" in df.columns:
        end_dt = pd.to_datetime(end_date, errors="coerce")
        if pd.notna(end_dt):
            df = df[df["date"] <= end_dt]

    rows = df.head(limit).to_dict(orient="records")
    result: list[CompanyNews] = []
    for row in rows:
        title = str(row.get("title", "")).strip()
        if not title:
            continue
        date_val = row.get("date")
        if isinstance(date_val, pd.Timestamp):
            date_str = date_val.strftime("%Y-%m-%d %H:%M:%S")
        else:
            date_str = str(date_val) if date_val is not None else ""

        result.append(
            CompanyNews(
                ticker=symbol,
                title=title,
                source=str(row.get("source", "")).strip(),
                date=date_str,
                url=str(row.get("url", "")).strip(),
                market=market,
                publish_time=date_str,
                content=str(row.get("content", "")).strip() or None,
                keyword=str(row.get("keyword", "")).strip() or None,
            )
        )

    return result


def get_company_news(
    symbol: str,
    start_date: str | None = None,
    end_date: str | None = None,
    limit: int = 10,
) -> list[IntegratedNewsEvent]:
    """Return integrated company news events with deterministic cross-verification."""
    from ..data.cache import DataCache
    from ..data.providers.factory import create_data_provider
    from ..data.unified_service import UnifiedDataService

    service = UnifiedDataService(
        provider=create_data_provider("akshare"),
        cache=DataCache(),
    )
    rows = service.get_company_news(
        ticker=symbol,
        start_date=start_date,
        end_date=end_date,
        limit=limit,
    )
    out: list[IntegratedNewsEvent] = []
    for row in rows:
        if isinstance(row, IntegratedNewsEvent):
            out.append(row)
        elif isinstance(row, dict):
            out.append(IntegratedNewsEvent(**row))
    return out
