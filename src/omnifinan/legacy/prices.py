"""Legacy market sessions, intraday resampling and Price conversions."""

import re
from datetime import datetime, timedelta
from typing import Literal

import akshare as ak
import pandas as pd

from ..data_models import MarketType, Price
from ..utils.holidays import filter_trading_days
from .common import (
    _call_akshare,
    _format_date,
    _format_output_date,
    _get_value_from_row,
    _safe_float_convert,
    _safe_int_convert,
    detect_market,
    logger,
    normalize_ticker,
)


def _is_crypto_symbol(symbol: str) -> bool:
    """Heuristic crypto symbol detection for holiday filtering bypass."""
    upper = symbol.upper()
    if "/" in upper or "-" in upper:
        return True
    quote_suffixes = ("USDT", "USDC", "BUSD", "BTC", "ETH")
    return any(upper.endswith(suffix) for suffix in quote_suffixes)


def _holiday_filter_market_code(market: MarketType, normalized_ticker: str) -> str | None:
    """Map MarketType to holiday filter market code used by utils.holidays."""
    if market == MarketType.US:
        return "US"
    if market == MarketType.HK:
        return "HK"
    if market in [MarketType.CHINA_SZ, MarketType.CHINA_SH, MarketType.CHINA_BJ, MarketType.CHINA]:
        return "A"
    if _is_crypto_symbol(normalized_ticker):
        # Crypto trades 24/7, do not remove weekend/holiday rows.
        return "NA"
    return None


def _apply_price_date_and_holiday_filters(
    df: pd.DataFrame,
    *,
    start_date: str | None,
    end_date: str | None,
    market: MarketType,
    normalized_ticker: str,
) -> pd.DataFrame:
    """Apply date-range clipping and market holiday filtering to fetched prices."""
    if df is None or df.empty:
        return pd.DataFrame()
    if "date" not in df.columns:
        return df

    filtered = df.copy()
    filtered["date"] = pd.to_datetime(filtered["date"], errors="coerce")
    filtered = filtered.dropna(subset=["date"])
    if filtered.empty:
        return filtered

    if start_date:
        start_dt = pd.to_datetime(start_date, errors="coerce")
        if pd.notna(start_dt):
            filtered = filtered[filtered["date"] >= start_dt]
    if end_date:
        end_dt = pd.to_datetime(end_date, errors="coerce")
        if pd.notna(end_dt):
            filtered = filtered[filtered["date"] <= end_dt]

    market_code = _holiday_filter_market_code(market, normalized_ticker)
    if market_code:
        try:
            calendar_input = filtered.rename(columns={"date": "time"})
            calendar_filtered = filter_trading_days(calendar_input, market=market_code)
            filtered = (
                calendar_filtered.rename(columns={"time": "date"})
                if "time" in calendar_filtered.columns
                else calendar_filtered
            )
        except Exception as holiday_error:
            logger.warning(
                "Holiday filter skipped for %s (%s): %s",
                normalized_ticker,
                market.name,
                holiday_error,
            )
            if "date" not in filtered.columns and "time" in filtered.columns:
                filtered = filtered.rename(columns={"time": "date"})
    if "date" in filtered.columns:
        return filtered.sort_values("date").reset_index(drop=True)
    return filtered.reset_index(drop=True)


def _normalize_interval(interval: str) -> str:
    normalized = str(interval or "1d").lower().strip()
    allowed = {"1d", "1m", "3m", "5m", "15m", "30m", "60m"}
    if normalized not in allowed:
        logger.warning("Unsupported interval '%s', fallback to '1d'.", interval)
        return "1d"
    return normalized


def _format_minute_datetime(date_str: str | None, default_dt: datetime) -> str:
    if not date_str:
        return default_dt.strftime("%Y-%m-%d %H:%M:%S")
    parsed = pd.to_datetime(date_str, errors="coerce")
    if pd.isna(parsed):
        return default_dt.strftime("%Y-%m-%d %H:%M:%S")
    if parsed.hour == 0 and parsed.minute == 0 and parsed.second == 0:
        return parsed.strftime("%Y-%m-%d 00:00:00")
    return parsed.strftime("%Y-%m-%d %H:%M:%S")


def _to_us_minute_symbol(symbol: str) -> str:
    # AkShare EastMoney US minute endpoint expects "105.MSFT" style symbols.
    if re.fullmatch(r"^\d+\.[A-Z\.]+$", symbol):
        return symbol
    return f"105.{symbol}"


def _standardize_price_columns(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    work = df.copy()
    cols = list(work.columns)
    lower_map = {str(col).lower(): col for col in cols}

    rename_map: dict[str, str] = {}
    if "date" in lower_map:
        rename_map[lower_map["date"]] = "date"
    elif "time" in lower_map:
        rename_map[lower_map["time"]] = "date"
    elif "datetime" in lower_map:
        rename_map[lower_map["datetime"]] = "date"

    if "open" in lower_map:
        rename_map[lower_map["open"]] = "open"
    if "close" in lower_map:
        rename_map[lower_map["close"]] = "close"
    if "high" in lower_map:
        rename_map[lower_map["high"]] = "high"
    if "low" in lower_map:
        rename_map[lower_map["low"]] = "low"
    if "volume" in lower_map:
        rename_map[lower_map["volume"]] = "volume"
    if "amount" in lower_map:
        rename_map[lower_map["amount"]] = "amount"

    work = work.rename(columns=rename_map)

    # Fallback for minute datasets where columns may be non-English:
    # [date, open, close, high, low, volume, amount, ...]
    col_names = list(work.columns)
    if "date" not in work.columns and len(col_names) >= 1:
        work = work.rename(columns={col_names[0]: "date"})
        col_names = list(work.columns)
    if "open" not in work.columns and len(col_names) >= 2:
        work = work.rename(columns={col_names[1]: "open"})
        col_names = list(work.columns)
    if "close" not in work.columns and len(col_names) >= 3:
        work = work.rename(columns={col_names[2]: "close"})
        col_names = list(work.columns)
    if "high" not in work.columns and len(col_names) >= 4:
        work = work.rename(columns={col_names[3]: "high"})
        col_names = list(work.columns)
    if "low" not in work.columns and len(col_names) >= 5:
        work = work.rename(columns={col_names[4]: "low"})
        col_names = list(work.columns)
    if "volume" not in work.columns and len(col_names) >= 6:
        work = work.rename(columns={col_names[5]: "volume"})
        col_names = list(work.columns)
    if "amount" not in work.columns and len(col_names) >= 7:
        work = work.rename(columns={col_names[6]: "amount"})

    return work


def _resample_intraday_prices(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    work = df.copy()
    work["date"] = pd.to_datetime(work["date"], errors="coerce")
    work = work.dropna(subset=["date"]).sort_values("date")
    if work.empty:
        return pd.DataFrame()

    for numeric_col in ("open", "high", "low", "close", "volume", "amount"):
        if numeric_col in work.columns:
            work[numeric_col] = pd.to_numeric(work[numeric_col], errors="coerce")

    agg_map: dict[str, str] = {}
    if "open" in work.columns:
        agg_map["open"] = "first"
    if "high" in work.columns:
        agg_map["high"] = "max"
    if "low" in work.columns:
        agg_map["low"] = "min"
    if "close" in work.columns:
        agg_map["close"] = "last"
    if "volume" in work.columns:
        agg_map["volume"] = "sum"
    if "amount" in work.columns:
        agg_map["amount"] = "sum"

    if not agg_map:
        return work

    rs = work.set_index("date").resample(rule).agg(agg_map).dropna(subset=["open", "high", "low", "close"])
    rs = rs.reset_index()
    rs["date"] = rs["date"].dt.strftime("%Y-%m-%d %H:%M:%S")
    return rs


def _finalize_price_volume_and_amount(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize and auto-complete `volume` (鎴愪氦閲? and `amount` (鎴愪氦棰?."""
    if df is None or df.empty:
        return df

    work = df.copy()
    for col in ("close", "volume", "amount"):
        if col not in work.columns:
            work[col] = pd.NA
        work[col] = pd.to_numeric(work[col], errors="coerce")

    close = work["close"]
    volume = work["volume"]
    amount = work["amount"]

    # If amount is missing but volume is present, estimate鎴愪氦棰?by close * volume.
    amount_fill_mask = amount.isna() & volume.notna() & close.notna()
    work.loc[amount_fill_mask, "amount"] = volume[amount_fill_mask] * close[amount_fill_mask]

    # If volume is missing but amount is present, infer鎴愪氦閲?by amount / close.
    volume_fill_mask = volume.isna() & amount.notna() & close.notna() & (close != 0)
    work.loc[volume_fill_mask, "volume"] = amount[volume_fill_mask] / close[volume_fill_mask]

    # Price model expects int volume; keep 0 when still missing after completion.
    work["volume"] = pd.to_numeric(work["volume"], errors="coerce").fillna(0)
    work["volume"] = work["volume"].clip(lower=0).round().astype("int64")

    # amount remains nullable float.
    work["amount"] = pd.to_numeric(work["amount"], errors="coerce")
    return work


# --- Unified API Functions ---


def get_prices(
    ticker: str,
    start_date: str | None = None,
    end_date: str | None = None,
    interval: Literal["1d", "1m", "3m", "5m", "15m", "30m", "60m"] = "1d",
    adjustment: Literal["qfq", "hfq", ""] = "",
    api: Literal["sina", "em"] = "sina",
    provider: Literal["akshare", "yfinance"] = "akshare",
    force: bool = False,
) -> list[Price]:
    """
    Fetch price data compatible with the original Price model structure.

    Args:
        ticker: The ticker symbol (e.g., "AAPL", "00700", "600519")
        start_date: Start date in "YYYY-MM-DD" format. Defaults to 1 year ago.
        end_date: End date in "YYYY-MM-DD" format. Defaults to yesterday.
        interval: K-line interval. Supports "1d", "1m", "3m", "5m", "15m", "30m", "60m".
        adjustment: Price adjustment type.
        api: Data source for daily bars, "sina" or "em".

    Returns:
        List[Price]: A list of price data objects matching the original structure.
    """
    # This function fetches directly from providers and does not use UnifiedDataService cache.
    # Keep `force` for API compatibility with service-level refresh control.
    _ = force
    if provider != "akshare":
        from ..data.providers.factory import create_data_provider

        external_provider = create_data_provider(provider)
        return external_provider.get_prices(
            ticker=ticker,
            start_date=start_date,
            end_date=end_date,
            interval=interval,
        )

    normalized_ticker = normalize_ticker(ticker)
    market = detect_market(normalized_ticker)
    interval = _normalize_interval(interval)
    intraday = interval != "1d"

    if normalized_ticker == "SH000001":
        normalized_ticker = "000001"

    end_date_ak = _format_date(end_date, default_delta_days=0)
    if start_date:
        start_date_ak = _format_date(start_date)
    else:
        end_dt = datetime.strptime(end_date_ak, "%Y%m%d")
        start_dt = end_dt - timedelta(days=365)
        start_date_ak = start_dt.strftime("%Y%m%d")

    logger.info(
        "Getting price history for %s (%s), interval=%s, from %s to %s",
        normalized_ticker,
        market.name,
        interval,
        start_date_ak,
        end_date_ak,
    )

    prices_list: list[Price] = []
    try:
        df = pd.DataFrame()

        if intraday:
            minute_period = "1" if interval == "3m" else interval.replace("m", "")
            minute_start = _format_minute_datetime(
                start_date,
                default_dt=datetime.now() - timedelta(days=7),
            )
            minute_end = _format_minute_datetime(
                end_date,
                default_dt=datetime.now(),
            )

            if market == MarketType.US:
                # AkShare US minute endpoint usually provides the most recent few sessions.
                df = _call_akshare(
                    ak.stock_us_hist_min_em,
                    symbol=_to_us_minute_symbol(normalized_ticker),
                    start_date=minute_start,
                    end_date=minute_end,
                )
            elif market == MarketType.HK:
                try:
                    df = _call_akshare(
                        ak.stock_hk_hist_min_em,
                        symbol=normalized_ticker,
                        period=minute_period,
                        start_date=minute_start,
                        end_date=minute_end,
                        adjust=adjustment,
                    )
                except TypeError:
                    df = _call_akshare(
                        ak.stock_hk_hist_min_em,
                        symbol=normalized_ticker,
                        period=minute_period,
                        start_date=minute_start,
                        end_date=minute_end,
                    )
            elif market in [MarketType.CHINA_SZ, MarketType.CHINA_SH, MarketType.CHINA_BJ]:
                try:
                    df = _call_akshare(
                        ak.stock_zh_a_hist_min_em,
                        symbol=normalized_ticker,
                        period=minute_period,
                        start_date=minute_start,
                        end_date=minute_end,
                        adjust=adjustment,
                    )
                except TypeError:
                    df = _call_akshare(
                        ak.stock_zh_a_hist_min_em,
                        symbol=normalized_ticker,
                        period=minute_period,
                        start_date=minute_start,
                        end_date=minute_end,
                    )
            else:
                logger.warning("Intraday not supported for market: %s", market.name)
                return []

            df = _standardize_price_columns(df)
            resample_rule_map = {
                "3m": "3min",
                "5m": "5min",
                "15m": "15min",
                "30m": "30min",
                "60m": "60min",
            }
            # US endpoint returns 1-minute bars; resample for requested higher intervals.
            # Also resample 3-minute bars for all markets because there is no direct 3m endpoint.
            if interval in resample_rule_map and (market == MarketType.US or interval == "3m"):
                df = _resample_intraday_prices(df, rule=resample_rule_map[interval])

        elif api == "sina":
            if market == MarketType.US:
                df = _call_akshare(ak.stock_us_daily, symbol=normalized_ticker, adjust=adjustment)
            elif market == MarketType.HK:
                df = _call_akshare(ak.stock_hk_daily, symbol=normalized_ticker, adjust=adjustment)
            elif market in [MarketType.CHINA_SZ, MarketType.CHINA_SH, MarketType.CHINA_BJ]:
                df = _call_akshare(
                    ak.stock_zh_a_daily,
                    symbol=f"{market.value}{normalized_ticker}",
                    start_date=start_date_ak,
                    end_date=end_date_ak,
                    adjust=adjustment,
                )
            df = _standardize_price_columns(df)

        elif api == "em":
            if market == MarketType.US:
                df = _call_akshare(
                    ak.stock_us_hist,
                    symbol=normalized_ticker,
                    period="daily",
                    start_date=start_date_ak,
                    end_date=end_date_ak,
                    adjust=adjustment,
                )
            elif market == MarketType.HK:
                df = _call_akshare(
                    ak.stock_hk_hist,
                    symbol=normalized_ticker,
                    period="daily",
                    start_date=start_date_ak,
                    end_date=end_date_ak,
                    adjust=adjustment,
                )
            else:
                df = _call_akshare(
                    ak.stock_zh_a_hist,
                    symbol=normalized_ticker,
                    period="daily",
                    start_date=start_date_ak,
                    end_date=end_date_ak,
                    adjust=adjustment,
                )
            df = _standardize_price_columns(df)

        if df is None or df.empty:
            logger.warning("No price data found for %s in the specified range.", normalized_ticker)
            return []

        filter_start = start_date
        filter_end = end_date
        if intraday:
            if filter_start and len(str(filter_start)) <= 10:
                filter_start = f"{filter_start} 00:00:00"
            if filter_end and len(str(filter_end)) <= 10:
                filter_end = f"{filter_end} 23:59:59"

        df = _apply_price_date_and_holiday_filters(
            df,
            start_date=filter_start,
            end_date=filter_end,
            market=market,
            normalized_ticker=normalized_ticker,
        )
        if df.empty:
            logger.warning("No price data left after filtering for %s", normalized_ticker)
            return []

        if "amount" not in df.columns:
            df["amount"] = None
        if "amplitude" not in df.columns:
            df["amplitude"] = None
        if "pct_change" not in df.columns:
            df["pct_change"] = df["close"].pct_change() * 100
        if "change_amount" not in df.columns:
            df["change_amount"] = df["close"].diff()
        if "turnover" not in df.columns:
            df["turnover"] = None

        df = _finalize_price_volume_and_amount(df)

        for _, row in df.iterrows():
            prices_list.append(
                Price(
                    open=_get_value_from_row(row, "open", _safe_float_convert),
                    high=_get_value_from_row(row, "high", _safe_float_convert),
                    low=_get_value_from_row(row, "low", _safe_float_convert),
                    close=_get_value_from_row(row, "close", _safe_float_convert),
                    volume=_get_value_from_row(row, "volume", _safe_int_convert),
                    time=_get_value_from_row(row, "date", _format_output_date),
                    amount=_get_value_from_row(row, "amount", _safe_float_convert),
                    amplitude=_get_value_from_row(row, "amplitude", _safe_float_convert),
                    pct_change=_get_value_from_row(row, "pct_change", _safe_float_convert),
                    change_amount=_get_value_from_row(row, "change_amount", _safe_float_convert),
                    turnover=_get_value_from_row(row, "turnover", _safe_float_convert),
                    market=market,
                )
            )

        logger.info("Successfully fetched %s price records for %s", len(prices_list), normalized_ticker)

    except Exception as e:
        logger.error(f"Error getting price history for {normalized_ticker}: {e}", exc_info=True)
        return []

    return prices_list


def prices_to_df(prices: list[Price]) -> pd.DataFrame:
    """
    Convert a list of Price objects (adhering to original structure with potential Nones)
    to a pandas DataFrame, setting DatetimeIndex.

    Args:
        prices: List of Price objects.

    Returns:
        pd.DataFrame: DataFrame containing price data with Date index.
    """
    if not prices:
        return pd.DataFrame()

    # Convert list of Pydantic models (or similar objects) to list of dicts
    # Assuming Price objects have a way to be converted to dict (e.g., Pydantic's model_dump)
    data = []
    for price in prices:
        if hasattr(price, "model_dump"):
            data.append(price.model_dump())
        elif hasattr(price, "__dict__"):
            data.append(vars(price))
        else:
            logger.error("Cannot convert Price object to dict. Skipping.")
            continue

    df = pd.DataFrame(data)

    # Set index - use 'time' field as defined in Price model
    date_col = "time"
    if date_col not in df.columns:
        logger.error(f"Date column '{date_col}' not found in Price data for DataFrame conversion.")
        return df  # Return df without index

    try:
        # Ensure the date column is suitable for conversion before setting index
        df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
        df = df.dropna(subset=[date_col])  # Drop rows where date conversion failed
        if not df.empty:
            df = df.set_index(pd.DatetimeIndex(df[date_col]))
            # Optionally drop the original column if it's now the index name or redundant
            if df.index.name == date_col:
                df = df.drop(columns=[date_col])
        else:
            logger.warning("DataFrame empty after dropping rows with invalid dates.")
            return pd.DataFrame()  # Return empty df
    except Exception as e:
        logger.error(f"Failed to set DatetimeIndex during DataFrame conversion: {e}")
        # Fallback: return df without index if conversion/setting fails

    # Ensure numeric columns (based on original Price model)
    numeric_cols = [
        "open",
        "high",
        "low",
        "close",
        "volume",
        "amount",
        "amplitude",
        "pct_change",
        "change_amount",
        "turnover",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Sort by index (date)
    if isinstance(df.index, pd.DatetimeIndex):
        df = df.sort_index()

    return df


def get_price_df(
    ticker: str,
    start_date: str | None = None,
    end_date: str | None = None,
    interval: Literal["1d", "1m", "3m", "5m", "15m", "30m", "60m"] = "1d",
    provider: Literal["akshare", "yfinance"] = "akshare",
) -> pd.DataFrame:
    """
    Fetch price data for the given ticker and convert directly to DataFrame,
    maintaining compatibility with the original data structure expectations.

    Args:
        ticker: The ticker symbol.
        start_date: Start date in "YYYY-MM-DD" format. Defaults to 1 year ago.
        end_date: End date in "YYYY-MM-DD" format. Defaults to yesterday.

    Returns:
        pd.DataFrame: DataFrame containing price data with Date index.
    """
    prices = get_prices(
        ticker,
        start_date,
        end_date,
        interval=interval,
        provider=provider,
    )
    return prices_to_df(prices)
