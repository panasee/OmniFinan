"""Internal Yahoo Finance adapter shared across OmniFinan modules."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import pandas as pd

from ..cache import DataCache
from ..symbols import is_crypto_ticker, normalize_crypto_price_ticker

_INDEX_ALIASES = {
    ".SPX": "^GSPC",
    "SPX": "^GSPC",
    "SPXW": "^GSPC",
    "^SPX": "^GSPC",
}


class YahooAdapter:
    def __init__(
        self,
        cache: DataCache | None = None,
        quote_ttl_seconds: int = 60,
        profile_ttl_seconds: int = 3600,
        resolution_ttl_seconds: int = 6 * 3600,
    ):
        self.cache = cache or DataCache()
        self.quote_ttl_seconds = quote_ttl_seconds
        self.profile_ttl_seconds = profile_ttl_seconds
        self.resolution_ttl_seconds = resolution_ttl_seconds

    def _import_yf(self):
        try:
            import yfinance as yf  # type: ignore
        except Exception as exc:  # pragma: no cover - dependency optional
            raise RuntimeError("yfinance not installed. Run `pip install yfinance`.") from exc
        return yf

    def _normalize_symbol(self, symbol: str) -> str:
        text = str(symbol or "").strip().upper()
        if not text:
            return text
        if is_crypto_ticker(text):
            return normalize_crypto_price_ticker(text)
        return _INDEX_ALIASES.get(text, text)

    @staticmethod
    def _flatten_history_columns(frame: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(frame.columns, pd.MultiIndex):
            return frame
        out = frame.copy()
        out.columns = [str(col[0]) if isinstance(col, tuple) and col else str(col) for col in out.columns]
        return out

    @staticmethod
    def _coerce_float(value: Any) -> float | None:
        try:
            if value is None or pd.isna(value):
                return None
            return float(value)
        except Exception:
            return None

    @staticmethod
    def _coerce_int(value: Any) -> int:
        try:
            if value is None or pd.isna(value):
                return 0
            return int(value)
        except Exception:
            return 0

    @staticmethod
    def _extract_symbol_history(frame: pd.DataFrame, symbol: str) -> pd.DataFrame:
        if frame is None or frame.empty:
            return pd.DataFrame()
        if not isinstance(frame.columns, pd.MultiIndex):
            return frame.copy()

        level0 = frame.columns.get_level_values(0).unique().tolist()
        level1 = frame.columns.get_level_values(1).unique().tolist()
        if symbol in level0:
            hist = frame[symbol]
        elif symbol in level1:
            hist = frame.xs(symbol, axis=1, level=1)
        else:
            return pd.DataFrame()
        return hist.copy()

    def _verify_symbol(self, symbol: str) -> dict[str, Any]:
        yf = self._import_yf()
        ticker = yf.Ticker(symbol)
        history = ticker.history(period="5d")
        exchange = ""
        try:
            info = getattr(ticker, "info", {}) or {}
            exchange = str(info.get("exchange", "") or "")
        except Exception:
            exchange = ""
        return {
            "resolved_symbol": symbol,
            "original_symbol": symbol,
            "exchange": exchange,
            "found": history is not None and not history.empty,
        }

    def resolve_symbol(self, symbol: str) -> dict[str, Any]:
        normalized = self._normalize_symbol(symbol)
        params = {"symbol": normalized}
        cached = self.cache.get(
            "yahoo_symbol_resolution",
            params,
            ttl_seconds=self.resolution_ttl_seconds,
        )
        if isinstance(cached, dict):
            return cached

        result = {"resolved_symbol": normalized, "original_symbol": normalized, "exchange": "", "found": False}
        if not normalized:
            self.cache.set("yahoo_symbol_resolution", params, result)
            return result

        candidates: list[str]
        if "." in normalized or normalized.startswith("^") or "-" in normalized or "=" in normalized:
            candidates = [normalized]
        else:
            candidates = [normalized, f"{normalized}.NS", f"{normalized}.BO"]

        for candidate in candidates:
            try:
                verified = self._verify_symbol(candidate)
            except Exception:
                continue
            if verified.get("found"):
                result = {
                    "resolved_symbol": verified["resolved_symbol"],
                    "original_symbol": normalized,
                    "exchange": verified.get("exchange", ""),
                    "found": True,
                }
                break

        self.cache.set("yahoo_symbol_resolution", params, result)
        return result

    def download_history(
        self,
        symbol: str,
        *,
        start_date: str | None = None,
        end_date: str | None = None,
        interval: str = "1d",
        period: str | None = None,
        auto_adjust: bool = False,
        threads: bool = False,
    ) -> pd.DataFrame:
        yf = self._import_yf()
        normalized = self._normalize_symbol(symbol)
        kwargs: dict[str, Any] = {
            "interval": interval,
            "auto_adjust": auto_adjust,
            "progress": False,
            "threads": threads,
        }
        if start_date is not None:
            kwargs["start"] = start_date
        if end_date is not None:
            kwargs["end"] = end_date
        if period is not None:
            kwargs["period"] = period
        frame = yf.download(normalized, **kwargs)
        if frame is None or frame.empty:
            return pd.DataFrame()
        return self._flatten_history_columns(frame)

    def get_quote_snapshot(self, symbol: str) -> dict[str, Any]:
        normalized = self._normalize_symbol(symbol)
        params = {"symbol": normalized}
        cached = self.cache.get(
            "yahoo_quote_snapshot",
            params,
            ttl_seconds=self.quote_ttl_seconds,
        )
        if isinstance(cached, dict):
            return cached

        yf = self._import_yf()
        ticker = yf.Ticker(normalized)
        fast_info = getattr(ticker, "fast_info", None) or {}
        info = getattr(ticker, "info", None) or {}

        def _pick(*values):
            for value in values:
                if value is not None:
                    return value
            return None

        payload = {
            "symbol": normalized,
            "market_cap": _pick(fast_info.get("market_cap"), info.get("marketCap")),
            "total_shares": _pick(fast_info.get("shares"), info.get("sharesOutstanding")),
            "last_price": _pick(fast_info.get("last_price"), info.get("currentPrice")),
            "trailing_pe": _pick(fast_info.get("trailing_pe"), info.get("trailingPE")),
            "price_to_book_ratio": info.get("priceToBook"),
            "price_to_sales_ratio": info.get("priceToSalesTrailing12Months"),
            "exchange": str(info.get("exchange", "") or ""),
            "quote_type": str(info.get("quoteType", "") or "").strip().lower(),
            "company_name": _pick(
                info.get("longName"),
                info.get("shortName"),
                info.get("displayName"),
                info.get("name"),
            ),
        }
        self.cache.set("yahoo_quote_snapshot", params, payload)
        return payload

    def get_quote_snapshots(self, symbols: list[str]) -> dict[str, dict[str, Any]]:
        normalized_symbols: list[str] = []
        seen: set[str] = set()
        for symbol in symbols:
            normalized = self._normalize_symbol(symbol)
            if normalized and normalized not in seen:
                seen.add(normalized)
                normalized_symbols.append(normalized)
        if not normalized_symbols:
            return {}

        params = {"symbols": sorted(normalized_symbols)}
        cached = self.cache.get(
            "yahoo_batch_quote_snapshots",
            params,
            ttl_seconds=self.quote_ttl_seconds,
        )
        if isinstance(cached, dict):
            return cached

        yf = self._import_yf()
        frame = yf.download(
            normalized_symbols,
            period="5d",
            group_by="ticker",
            progress=False,
            threads=True,
            auto_adjust=False,
        )

        results: dict[str, dict[str, Any]] = {}
        for normalized in normalized_symbols:
            hist = self._extract_symbol_history(frame, normalized)
            hist = hist.dropna(how="all") if not hist.empty else hist
            if hist.empty or "Close" not in hist:
                continue

            last_price = self._coerce_float(hist["Close"].iloc[-1])
            if last_price is None:
                continue
            previous_close = last_price
            if len(hist) >= 2:
                previous_close = self._coerce_float(hist["Close"].iloc[-2]) or last_price
            change = last_price - previous_close
            change_percent = (change / previous_close) * 100.0 if previous_close else 0.0

            payload = {
                "symbol": normalized,
                "market_cap": None,
                "total_shares": None,
                "last_price": last_price,
                "previous_close": previous_close,
                "change": change,
                "change_percent": change_percent,
                "trailing_pe": None,
                "price_to_book_ratio": None,
                "price_to_sales_ratio": None,
                "exchange": "",
                "quote_type": "",
                "company_name": None,
                "open": self._coerce_float(hist["Open"].iloc[-1]) if "Open" in hist else None,
                "high": self._coerce_float(hist["High"].iloc[-1]) if "High" in hist else None,
                "low": self._coerce_float(hist["Low"].iloc[-1]) if "Low" in hist else None,
                "volume": self._coerce_int(hist["Volume"].iloc[-1]) if "Volume" in hist else 0,
            }
            results[normalized] = payload
            self.cache.set("yahoo_quote_snapshot", {"symbol": normalized}, payload)

        self.cache.set("yahoo_batch_quote_snapshots", params, results)
        return results

    def get_company_name(self, symbol: str) -> str | None:
        normalized = self._normalize_symbol(symbol)
        params = {"symbol": normalized}
        cached = self.cache.get(
            "yahoo_company_name",
            params,
            ttl_seconds=self.profile_ttl_seconds,
        )
        if cached is not None:
            return str(cached) if cached else None

        try:
            name = self.get_quote_snapshot(normalized).get("company_name")
        except Exception:
            name = None
        self.cache.set("yahoo_company_name", params, name)
        return str(name) if name else None

    def get_asset_kind(self, symbol: str) -> str:
        normalized = self._normalize_symbol(symbol)
        params = {"symbol": normalized}
        cached = self.cache.get(
            "yahoo_asset_kind",
            params,
            ttl_seconds=self.profile_ttl_seconds,
        )
        if isinstance(cached, str) and cached:
            return cached

        quote_type = ""
        try:
            quote_type = str(self.get_quote_snapshot(normalized).get("quote_type") or "").strip().lower()
        except Exception:
            quote_type = ""
        asset_kind = "etf" if quote_type in {"etf", "mutualfund", "fund"} else "equity"
        self.cache.set("yahoo_asset_kind", params, asset_kind)
        return asset_kind


@lru_cache(maxsize=1)
def get_default_yahoo_adapter() -> YahooAdapter:
    return YahooAdapter()
