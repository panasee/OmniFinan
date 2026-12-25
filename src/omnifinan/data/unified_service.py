"""Legacy cached service. Concrete provider bindings stay here for callers and tests."""

from __future__ import annotations

from typing import Any

from ..analysis.options import compute_chain_analytics
from ..data_models import MarketType
from .cache import DataCache
from .news import _coerce_company_news_rows, fetch_search_news, integrate_news_rows
from .providers.base import DataProvider
from .providers.moomoo_options_provider import MoomooOptionsProvider
from .providers.yahoo_adapter import get_default_yahoo_adapter
from .providers.yfinance_provider import YFinanceProvider
from .services.companies import CompanyEventsMixin
from .services.gex import GammaExposureMixin
from .services.macro import MacroMixin
from .services.market import MarketMixin
from .services.options import OptionChainsMixin
from .services.records import RecordsMixin


class UnifiedDataService(
    MarketMixin,
    CompanyEventsMixin,
    MacroMixin,
    OptionChainsMixin,
    GammaExposureMixin,
    RecordsMixin,
):
    """Share a single provider, cache and lifetime across all query domains."""

    def __init__(self, provider: DataProvider, cache: DataCache | None = None, ttl_seconds: int = 3600):
        self.provider = provider
        self.cache = cache or DataCache()
        self.ttl_seconds = ttl_seconds
        self._crypto_provider: DataProvider | None = None
        self._moomoo_options_provider: MoomooOptionsProvider | None = None
        self.cache.cleanup_expired(ttl_seconds)

    def _get_crypto_provider(self) -> DataProvider:
        if self._crypto_provider is None:
            self._crypto_provider = YFinanceProvider()
        return self._crypto_provider

    def _get_moomoo_options_provider(self) -> MoomooOptionsProvider:
        if self._moomoo_options_provider is None:
            self._moomoo_options_provider = MoomooOptionsProvider()
        return self._moomoo_options_provider

    @staticmethod
    def _try_yfinance_realtime_price(
        symbol: str,
        fallback_price: float | None,
        fallback_source: str | None,
    ) -> tuple[float | None, str | None]:
        """Try to get a real-time price from yfinance for intraday consistency.

        Returns the yfinance price if available, otherwise the fallback.
        """
        try:
            snapshot = get_default_yahoo_adapter().get_quote_snapshot(symbol)
            price = snapshot.get("last_price")
            yf_symbol = str(snapshot.get("symbol") or str(symbol).strip().upper())
            if price is not None and float(price) > 0:
                return float(price), f"yfinance:realtime:{yf_symbol}"
        except Exception:
            pass
        return fallback_price, fallback_source

    def _normalize_raw_news(
        self,
        ticker: str,
        market: MarketType,
        items: list[Any],
    ) -> list[dict[str, Any]]:
        return _coerce_company_news_rows(ticker, market, items)

    def _fetch_company_news_raw(
        self,
        ticker: str,
        market: MarketType,
        start_date: str | None,
        end_date: str | None,
        limit: int,
    ) -> list[dict[str, Any]]:
        if market in {MarketType.CHINA, MarketType.CHINA_SH, MarketType.CHINA_SZ, MarketType.CHINA_BJ}:
            return _coerce_company_news_rows(
                ticker,
                market,
                self.provider.get_company_news_raw(
                    ticker=ticker,
                    start_date=start_date,
                    end_date=end_date,
                    limit=limit,
                ),
            )
        if market in {MarketType.US, MarketType.HK}:
            return fetch_search_news(
                ticker=ticker,
                market=market,
                start_date=start_date,
                end_date=end_date,
                limit=limit,
            )
        return []

    def get_quote_snapshots(self, symbols: list[str]) -> dict[str, dict[str, Any]]:
        clean_symbols = [str(symbol or "").strip() for symbol in symbols if str(symbol or "").strip()]
        if not clean_symbols:
            return {}
        try:
            return get_default_yahoo_adapter().get_quote_snapshots(clean_symbols)
        except Exception:
            return {}

    # Resolve replaceable dependencies at call time, including for already-created services.
    @staticmethod
    def _yahoo_adapter():
        return get_default_yahoo_adapter()

    @staticmethod
    def _integrate_news_rows(**kwargs):
        return integrate_news_rows(**kwargs)

    @staticmethod
    def _compute_chain_analytics(rows, **kwargs):
        return compute_chain_analytics(rows, **kwargs)
