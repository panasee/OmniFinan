from __future__ import annotations

import sys
from types import SimpleNamespace

import pandas as pd

from omnifinan.data.cache import DataCache
from omnifinan.data.providers.yahoo_adapter import YahooAdapter


class _FakeTicker:
    def __init__(self, symbol: str, state: dict[str, object]):
        self._symbol = symbol
        self._state = state

    @property
    def fast_info(self):
        data = self._state["fast_info"].get(self._symbol, {})
        return data

    @property
    def info(self):
        data = self._state["info"].get(self._symbol, {})
        return data

    def history(self, period: str = "5d"):
        self._state["history_calls"].append((self._symbol, period))
        frame = self._state["history"].get(self._symbol)
        if frame is None:
            return pd.DataFrame()
        return frame.copy()


def _install_fake_yfinance(monkeypatch, state: dict[str, object]) -> None:
    def _ticker(symbol: str):
        state["ticker_calls"].append(symbol)
        return _FakeTicker(symbol, state)

    def _download(
        symbol: str,
        start=None,
        end=None,
        interval: str = "1d",
        auto_adjust: bool = False,
        progress: bool = False,
        threads: bool = False,
        period=None,
        group_by=None,
    ):
        state["download_calls"].append(
            {
                "symbol": symbol,
                "start": start,
                "end": end,
                "interval": interval,
                "auto_adjust": auto_adjust,
                "progress": progress,
                "threads": threads,
                "period": period,
                "group_by": group_by,
            }
        )
        key = tuple(symbol) if isinstance(symbol, (list, tuple)) else symbol
        frame = state["downloads"].get(key)
        if frame is None:
            return pd.DataFrame()
        return frame.copy()

    fake = SimpleNamespace(Ticker=_ticker, download=_download)
    monkeypatch.setitem(sys.modules, "yfinance", fake)


def test_quote_snapshot_prefers_fast_info_and_uses_cache(monkeypatch, tmp_path) -> None:
    state = {
        "ticker_calls": [],
        "download_calls": [],
        "history_calls": [],
        "fast_info": {
            "AAPL": {
                "market_cap": 1_000_000_000,
                "shares": 5_000_000,
                "last_price": 201.25,
                "trailing_pe": 29.4,
            }
        },
        "info": {
            "AAPL": {
                "marketCap": 900_000_000,
                "sharesOutstanding": 4_000_000,
                "currentPrice": 199.0,
                "priceToBook": 12.3,
                "priceToSalesTrailing12Months": 7.8,
                "quoteType": "EQUITY",
                "exchange": "NMS",
                "longName": "Apple Inc.",
            }
        },
        "history": {},
        "downloads": {},
    }
    _install_fake_yfinance(monkeypatch, state)
    adapter = YahooAdapter(cache=DataCache(root=tmp_path / "cache", max_entries_per_namespace=20))

    first = adapter.get_quote_snapshot("AAPL")
    second = adapter.get_quote_snapshot("AAPL")

    assert first["market_cap"] == 1_000_000_000
    assert first["total_shares"] == 5_000_000
    assert first["last_price"] == 201.25
    assert first["quote_type"] == "equity"
    assert first["company_name"] == "Apple Inc."
    assert second == first
    assert state["ticker_calls"] == ["AAPL"]


def test_resolve_symbol_tries_suffixes_and_caches(monkeypatch, tmp_path) -> None:
    state = {
        "ticker_calls": [],
        "download_calls": [],
        "history_calls": [],
        "fast_info": {},
        "info": {
            "INFY.BO": {"exchange": "BSE"},
        },
        "history": {
            "INFY": pd.DataFrame(),
            "INFY.NS": pd.DataFrame(),
            "INFY.BO": pd.DataFrame({"Close": [1.0, 2.0]}),
        },
        "downloads": {},
    }
    _install_fake_yfinance(monkeypatch, state)
    adapter = YahooAdapter(cache=DataCache(root=tmp_path / "cache", max_entries_per_namespace=20))

    first = adapter.resolve_symbol("INFY")
    second = adapter.resolve_symbol("INFY")

    assert first["resolved_symbol"] == "INFY.BO"
    assert first["exchange"] == "BSE"
    assert first["found"] is True
    assert second == first
    assert state["ticker_calls"] == ["INFY", "INFY.NS", "INFY.BO"]


def test_download_history_flattens_multiindex_columns(monkeypatch, tmp_path) -> None:
    columns = pd.MultiIndex.from_tuples(
        [
            ("Open", "MSFT"),
            ("High", "MSFT"),
            ("Low", "MSFT"),
            ("Close", "MSFT"),
            ("Volume", "MSFT"),
        ]
    )
    frame = pd.DataFrame(
        [[100.0, 110.0, 95.0, 105.0, 1234]],
        index=pd.to_datetime(["2026-04-01"]),
        columns=columns,
    )
    state = {
        "ticker_calls": [],
        "download_calls": [],
        "history_calls": [],
        "fast_info": {},
        "info": {},
        "history": {},
        "downloads": {"MSFT": frame},
    }
    _install_fake_yfinance(monkeypatch, state)
    adapter = YahooAdapter(cache=DataCache(root=tmp_path / "cache", max_entries_per_namespace=20))

    out = adapter.download_history("MSFT", start_date="2026-04-01", end_date="2026-04-02")

    assert list(out.columns) == ["Open", "High", "Low", "Close", "Volume"]
    assert float(out["Close"].iloc[0]) == 105.0
    assert state["download_calls"][0]["symbol"] == "MSFT"


def test_get_quote_snapshots_batches_quotes_and_uses_cache(monkeypatch, tmp_path) -> None:
    columns = pd.MultiIndex.from_tuples(
        [
            ("AAPL", "Open"),
            ("AAPL", "High"),
            ("AAPL", "Low"),
            ("AAPL", "Close"),
            ("AAPL", "Volume"),
            ("MSFT", "Open"),
            ("MSFT", "High"),
            ("MSFT", "Low"),
            ("MSFT", "Close"),
            ("MSFT", "Volume"),
        ]
    )
    frame = pd.DataFrame(
        [
            [190.0, 191.0, 188.0, 189.0, 1000, 410.0, 412.0, 408.0, 409.0, 2000],
            [200.0, 202.0, 198.0, 201.5, 1200, 415.0, 417.0, 413.0, 416.5, 2500],
        ],
        index=pd.to_datetime(["2026-04-01", "2026-04-02"]),
        columns=columns,
    )
    state = {
        "ticker_calls": [],
        "download_calls": [],
        "history_calls": [],
        "fast_info": {},
        "info": {},
        "history": {},
        "downloads": {("AAPL", "MSFT"): frame},
    }
    _install_fake_yfinance(monkeypatch, state)
    adapter = YahooAdapter(cache=DataCache(root=tmp_path / "cache", max_entries_per_namespace=20))

    first = adapter.get_quote_snapshots(["AAPL", "MSFT"])
    second = adapter.get_quote_snapshots(["MSFT", "AAPL"])

    assert first["AAPL"]["last_price"] == 201.5
    assert first["AAPL"]["previous_close"] == 189.0
    assert first["AAPL"]["change"] == 12.5
    assert round(first["AAPL"]["change_percent"], 2) == 6.61
    assert first["MSFT"]["last_price"] == 416.5
    assert first["MSFT"]["volume"] == 2500
    assert second == first
    assert len(state["download_calls"]) == 1
    assert state["download_calls"][0]["symbol"] == ["AAPL", "MSFT"]
