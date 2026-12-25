"""The old imports remain callable without starting an external provider."""

import pandas as pd

from omnifinan import unified_api as api
from omnifinan.legacy import prices


def test_legacy_imports_and_raw_news_delegation(monkeypatch):
    names = (
        "detect_market",
        "normalize_ticker",
        "get_prices",
        "prices_to_df",
        "get_price_df",
        "get_financial_metrics",
        "get_market_cap",
        "search_line_items",
        "get_insider_trades",
        "get_stock_news",
        "get_company_news",
        "get_stock_option_chain",
        "get_futures_option_chain",
        "get_macro_indicators",
        "get_macro_indicators_structured",
        "structure_macro_indicators",
    )
    for name in names:
        assert callable(getattr(api, name))
    calls = []
    monkeypatch.setattr(api, "get_stock_news", lambda **kwargs: calls.append(kwargs))
    api._get_company_news_raw("AAPL", limit=3)
    assert calls == [{"symbol": "AAPL", "start_date": None, "end_date": None, "limit": 3}]
    assert api.normalize_ticker("AAPL.US") == "AAPL"


def test_legacy_prices_round_trip_through_old_entry(monkeypatch):
    def history(ticker, start_date, end_date, *, interval, provider):
        assert (ticker, start_date, end_date) == ("AAPL", "2024-04-01", "2024-04-03")
        assert (interval, provider) == ("1d", "yfinance")
        return [
            api.Price(open=10, close=close, high=13, low=9, volume=20, time=day)
            for day, close in [("2024-04-02", 12), ("2024-04-01", 11)]
        ]

    monkeypatch.setattr(prices, "get_prices", history)
    frame = api.get_price_df("AAPL", "2024-04-01", "2024-04-03", provider="yfinance")
    assert frame.index.tolist() == [pd.Timestamp("2024-04-01"), pd.Timestamp("2024-04-02")]
    assert frame["close"].tolist() == [11, 12]
