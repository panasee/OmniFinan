from __future__ import annotations

from pathlib import Path

from omnifinan.agents.risk_manager import risk_management_agent
from omnifinan.data.cache import DataCache
from omnifinan.data.providers.base import DataProvider
from omnifinan.data.unified_service import UnifiedDataService
from omnifinan.data_models import CompanyNews, FinancialMetrics, InsiderTrade, LineItem, MarketType, Price


class _DummyProvider(DataProvider):
    def get_prices(
        self,
        ticker: str,
        start_date: str | None = None,
        end_date: str | None = None,
        interval: str = "1d",
    ) -> list[Price]:
        _ = ticker, start_date, end_date, interval
        return [
            Price(
                open=100.0,
                high=101.0,
                low=99.0,
                close=100.0,
                volume=100,
                amount=10000.0,
                time="2025-01-01",
                market=MarketType.US,
            ),
            Price(
                open=110.0,
                high=111.0,
                low=109.0,
                close=110.0,
                volume=120,
                amount=13200.0,
                time="2025-01-02",
                market=MarketType.US,
            ),
        ]

    def get_financial_metrics(
        self, ticker: str, end_date: str | None = None, period: str = "ttm", limit: int = 1
    ) -> list[FinancialMetrics]:
        return []

    def search_line_items(self, ticker: str, period: str = "ttm", limit: int = 10) -> list[LineItem]:
        return []

    def get_company_news_raw(
        self,
        ticker: str,
        start_date: str | None = None,
        end_date: str | None = None,
        limit: int = 10,
    ) -> list[CompanyNews]:
        return []

    def get_insider_trades(
        self,
        ticker: str,
        end_date: str,
        start_date: str | None = None,
        limit: int = 1000,
    ) -> list[InsiderTrade]:
        return []

    def get_market_cap(self, ticker: str, end_date: str | None = None) -> float | None:
        return None

    def get_macro_indicators(
        self, start_date: str | None = None, end_date: str | None = None
    ) -> dict:
        return {}


def _cache(tmp_path: Path) -> DataCache:
    return DataCache(root=tmp_path / "cache", max_entries_per_namespace=20)


def test_risk_management_agent_uses_batch_quote_snapshot_for_current_price(monkeypatch, tmp_path: Path):
    service = UnifiedDataService(provider=_DummyProvider(), cache=_cache(tmp_path))

    monkeypatch.setattr(
        service,
        "get_quote_snapshots",
        lambda symbols: {"AAPL": {"last_price": 123.45}},
    )

    state = {
        "messages": [],
        "data": {
            "tickers": ["AAPL"],
            "portfolio": {
                "cash": 1000.0,
                "positions": {"AAPL": {"long": 2, "short": 0}},
            },
            "start_date": "2025-01-01",
            "end_date": "2025-01-02",
            "analyst_signals": {},
        },
        "metadata": {
            "show_reasoning": False,
            "data_service": service,
        },
    }

    out = risk_management_agent(state)
    risk_data = out["data"]["analyst_signals"]["risk_management_agent"]["AAPL"]

    assert risk_data["current_price"] == 123.45
    assert risk_data["reasoning"]["portfolio_value"] == 1246.9
