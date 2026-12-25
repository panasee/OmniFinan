"""Regression coverage for the cached service's original import and patch points."""

from unittest.mock import Mock

import pytest

from omnifinan.data import unified_service as facade
from omnifinan.data.cache import DataCache
from omnifinan.data.providers.base import DataProvider
from omnifinan.data_models import MarketType


@pytest.fixture
def service(tmp_path):
    return facade.UnifiedDataService(Mock(spec=DataProvider), DataCache(root=tmp_path / "cache"))


def test_market_query_and_record_helpers_share_provider_and_cache(service):
    service.provider.get_market_cap.return_value = 125.0
    assert service.get_market_cap("AAPL", "2026-03-04") == 125.0
    assert service.get_market_cap("AAPL", "2026-03-04") == 125.0
    service.provider.get_market_cap.assert_called_once_with(ticker="AAPL", end_date="2026-03-04")


def test_normalize_raw_news_matches_provider_result(service):
    items = [{"ticker": "600519", "title": "Annual report", "date": "2026-03-04"}, {}]
    service.provider.get_company_news_raw.return_value = items
    normalized = service._normalize_raw_news("600519", MarketType.CHINA_SH, items)
    assert [row["title"] for row in normalized] == ["Annual report"]
    assert service._fetch_company_news_raw("600519", MarketType.CHINA_SH, None, None, 10) == normalized


def test_realtime_price_remains_static_and_uses_late_adapter_binding(service, monkeypatch):
    adapter = Mock()
    adapter.get_quote_snapshot.return_value = {"last_price": 200.5}
    monkeypatch.setattr(facade, "get_default_yahoo_adapter", lambda: adapter)
    expected = (200.5, "yfinance:realtime:AAPL")
    assert facade.UnifiedDataService._try_yfinance_realtime_price("AAPL", None, None) == expected
    assert service._try_yfinance_realtime_price("AAPL", None, None) == expected


def test_chain_analytics_resolves_dependencies_on_existing_instance(service, monkeypatch):
    rows = [{"strike": 3000}]
    chain = Mock(return_value={"data": rows, "meta": {"snapshot_date": "2026-03-04"}})
    analytics = Mock(return_value={"contracts": 1})
    monkeypatch.setattr(service, "get_futures_option_chain", chain)
    monkeypatch.setattr(facade, "compute_chain_analytics", analytics)
    result = service.get_futures_option_chain_analytics("ES", underlying_price=3050)
    assert result["analytics"] == {"contracts": 1}
    assert analytics.call_args.args == (rows,)
    assert analytics.call_args.kwargs["snapshot_date"] == "2026-03-04"
    assert analytics.call_args.kwargs["underlying_price"] == 3050
