"""Ticker normalization, source pacing and scalar conversions."""

import re
import time
from datetime import date, datetime, timedelta
from typing import Any

import pandas as pd
from pyomnix.omnix_logger import get_logger

from ..data_models import MarketType

logger = get_logger("unified_api")

AKSHARE_REQUEST_INTERVAL_SECONDS = 0.5
AKSHARE_MAX_RETRIES = 3


def normalize_ticker(ticker: str) -> str:
    """
    Normalizes the ticker symbol for use with akshare functions.
    Removes common suffixes like .SH, .SZ, .HK, .O, .N etc.
    Keeps the core identifier.

    For crypto tickers (e.g. "BTC", "BTC/USDT", "BTC-USDT"), normalizes to
    canonical pair format like "BTC-USDT".  Bare symbols default to USDT quote.
    """
    from ..data.symbols import is_crypto_ticker, normalize_crypto_ticker

    if is_crypto_ticker(ticker):
        return normalize_crypto_ticker(ticker)

    raw = ticker.strip().upper()

    # Index/option-underlying aliases (canonicalize to Yahoo-style caret indices).
    index_alias_map = {
        "SPX": "^SPX",
        ".SPX": "^SPX",
        "SPXW": "^SPX",
        "NDX": "^NDX",
        ".NDX": "^NDX",
        "NDXW": "^NDX",
        "VIX": "^VIX",
        ".VIX": "^VIX",
        "VVIX": "^VVIX",
        ".VVIX": "^VVIX",
    }
    if raw in index_alias_map:
        return index_alias_map[raw]

    # Strip a leading dot for generic dot-prefixed symbols.
    if raw.startswith(".") and len(raw) > 1:
        raw = raw[1:]

    # Remove common exchange suffixes
    ticker = re.sub(
        r"\.(US|SH|SZ|HK|O|N|L|DE|PA|AS|MI|VX|SW|CO|HE|ST|OL|IC|KS|KQ|TWO|TW|BK|CR|SA|TL|JK|NZ|AX|IS|TO|NE|BR|VI)$",
        "",
        raw,
        flags=re.IGNORECASE,
    )
    # For HK stocks, ensure leading zeros for 5 digits if purely numeric
    if re.match(r"^\d{1,5}$", ticker):
        return ticker.zfill(5)
    # For US stocks or others, return as is after removing suffix
    return ticker


def _call_akshare(func, *args, **kwargs):
    """Call an AkShare function with fixed request interval and retry."""
    last_exc: Exception | None = None
    for attempt in range(1, AKSHARE_MAX_RETRIES + 1):
        # Keep a fixed spacing between requests to reduce remote disconnect/rate-limit pressure.
        if AKSHARE_REQUEST_INTERVAL_SECONDS > 0:
            time.sleep(AKSHARE_REQUEST_INTERVAL_SECONDS)
        try:
            return func(*args, **kwargs)
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if attempt >= AKSHARE_MAX_RETRIES:
                raise
            logger.warning(
                "AkShare call failed (%s), retry %s/%s: %s",
                getattr(func, "__name__", str(func)),
                attempt,
                AKSHARE_MAX_RETRIES,
                exc,
            )
    if last_exc is not None:
        raise last_exc


def detect_market(normalized_ticker: str) -> MarketType:
    """
    Detects the market type based on the normalized ticker format.
    Also distinguishes between Shanghai (SH) and Shenzhen (SZ) stocks within China market.

    Returns:
        MarketType: The market type (US, CHINA, HK, CRYPTO)
    """
    from ..data.symbols import is_crypto_ticker

    # Crypto check — must come before US regex since bare symbols like BTC
    # would otherwise match the 1-5 uppercase letter US pattern.
    if is_crypto_ticker(normalized_ticker):
        logger.debug(f"Detected Market: CRYPTO for {normalized_ticker}")
        return MarketType.CRYPTO

    # Hong Kong: 5 digits (already zero-padded by normalize_ticker)
    if re.fullmatch(r"^\d{5}$", normalized_ticker):
        # Basic check, might need refinement if clashes occur (e.g., US OTC)
        logger.debug(f"Detected Market: HK for {normalized_ticker}")
        return MarketType.HK

    if normalized_ticker == "SH000001":
        return MarketType.CHINA_SH

    # China A-shares: 6 digits
    if re.match(r"^\d{6}$", normalized_ticker):
        # Shanghai (SH) stocks start with 6 or 9
        if normalized_ticker.startswith(("5", "6", "9")):
            logger.debug(f"Detected Market: CHINA (SH) for {normalized_ticker}")
            return MarketType.CHINA_SH
        # Shenzhen (SZ) stocks start with 0, 3, or 2
        elif normalized_ticker.startswith(("0", "3", "2", "4", "8")):
            logger.debug(f"Detected Market: CHINA (SZ) for {normalized_ticker}")
            if normalized_ticker == "000001":
                logger.info("Use sh000001 for SSE Index")
            return MarketType.CHINA_SZ
        elif normalized_ticker.startswith(("4", "8")):
            logger.debug(f"Detected Market: CHINA (BJ) for {normalized_ticker}")
            return MarketType.CHINA_BJ

    # US indices in Yahoo caret form.
    if normalized_ticker.startswith("^") and re.fullmatch(r"^\^[A-Z0-9]{1,10}$", normalized_ticker):
        logger.debug(f"Detected Market: US (index) for {normalized_ticker}")
        return MarketType.US

    # US stocks: 1-5 letters, possibly with .A/.B suffix
    if re.fullmatch(r"^[A-Z]{1,5}(\.(A|B))?$", normalized_ticker):
        logger.debug(f"Detected Market: US for {normalized_ticker}")
        return MarketType.US

    # Unknown market
    logger.warning(f"Cannot determine market for ticker: {normalized_ticker}")
    return MarketType.UNKNOWN


def _safe_float_convert(value, default=None) -> float | None:
    """Safely converts a value to float, returning default (None) if conversion fails."""
    if pd.isna(value) or value == "-":
        return default
    try:
        return float(value)
    except (ValueError, TypeError):
        return default


def _safe_int_convert(value, default=None) -> int | None:
    """Safely converts a value to int, returning default (None) if conversion fails."""
    if pd.isna(value) or value == "-":
        return default
    try:
        # Handle potential floats before converting to int
        return int(float(value))
    except (ValueError, TypeError):
        return default


def _safe_numeric_with_cn_unit(value, default=None) -> float | None:
    """Parse numeric values from float/int/strings with optional Chinese units."""
    if value is None or pd.isna(value):
        return default
    if isinstance(value, (int, float)):
        try:
            return float(value)
        except Exception:
            return default
    text = str(value).strip()
    if not text or text == "-":
        return default
    nums = re.findall(r"[-+]?\d*\.?\d+", text.replace(",", ""))
    if not nums:
        return default
    try:
        base = float(nums[0])
    except Exception:
        return default
    if "亿" in text:
        return base * 1e8
    if "万" in text:
        return base * 1e4
    return base


def _kv_from_item_value_df(df: pd.DataFrame | None) -> dict[str, Any]:
    """Convert AkShare item/value style dataframe to key-value mapping."""
    if df is None or df.empty:
        return {}
    cols = set(df.columns.astype(str))
    if {"item", "value"}.issubset(cols):
        out: dict[str, Any] = {}
        for _, row in df.iterrows():
            k = str(row.get("item", "")).strip()
            if k:
                out[k] = row.get("value")
        return out
    if len(df) > 0:
        row0 = df.iloc[0]
        return {str(k): row0[k] for k in row0.index}
    return {}


def _format_date(date_str: str | None, default_delta_days: int = 0) -> str:
    """Formats date string to YYYYMMDD, providing default if None."""
    if date_str:
        try:
            return datetime.strptime(date_str, "%Y-%m-%d").strftime("%Y%m%d")
        except ValueError:
            logger.warning(f"Invalid date format: {date_str}. Using default.")
            # Fall through to default
    # Default logic (yesterday or based on delta)
    return (datetime.now() - timedelta(days=default_delta_days)).strftime("%Y%m%d")


def _format_output_date(date_input) -> str | None:
    """Converts date-like input to output string. Keeps time for intraday values."""
    if pd.isna(date_input):
        return None
    if isinstance(date_input, str):
        try:
            # Handle YYYYMMDD
            if len(date_input) == 8 and date_input.isdigit():
                return datetime.strptime(date_input, "%Y%m%d").strftime("%Y-%m-%d")
            parsed = pd.to_datetime(date_input)
            if parsed.hour == 0 and parsed.minute == 0 and parsed.second == 0:
                return parsed.strftime("%Y-%m-%d")
            return parsed.strftime("%Y-%m-%d %H:%M:%S")
        except Exception:
            logger.debug(f"Could not parse date string: {date_input}")
            return date_input  # Return original string if parsing fails as a fallback? Or None? Let's return None for consistency.
            # return None
    elif isinstance(date_input, (date, pd.Timestamp)):
        if isinstance(date_input, pd.Timestamp):
            if date_input.hour == 0 and date_input.minute == 0 and date_input.second == 0:
                return date_input.strftime("%Y-%m-%d")
            return date_input.strftime("%Y-%m-%d %H:%M:%S")
        return date_input.strftime("%Y-%m-%d")
    logger.debug(f"Could not format date input (type {type(date_input)}): {date_input}")
    return None  # Fallback


def _get_value_from_row(row: pd.Series, key: str, converter: callable, default=None) -> Any:
    """Gets value from series, handles missing key, calls converter."""
    if key in row.index:
        return converter(row.get(key))
    return default
