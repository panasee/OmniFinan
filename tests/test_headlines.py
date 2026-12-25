from types import SimpleNamespace

import pandas as pd
import pytest
import requests
import yfinance as yf
from curl_cffi.requests import RequestsError

from omnifinan import data
from omnifinan.data.providers import headlines


@pytest.mark.parametrize("dataset", ["headlines", "bars"])
def test_yahoo_transport_error_keeps_query_context(monkeypatch, dataset):
    def offline(**kwargs):
        raise RequestsError("network offline")

    monkeypatch.setattr(
        yf, "Ticker", lambda symbol: SimpleNamespace(history=offline, get_news=offline)
    )
    with pytest.raises(data.DataError) as error:
        if dataset == "bars":
            data.bars("US:STOCK:AAPL", source="yahoo", start="2024-05-02", end="2024-05-03")
        else:
            data.headlines("US:STOCK:AAPL", source="yahoo")
    assert error.value.source == "yahoo"
    assert error.value.dataset == dataset
    assert error.value.subject == "US:STOCK:AAPL"
    assert isinstance(error.value.__cause__, RequestsError)


def _article(uid, ticker="AAPL", premium=False):
    return {
        "id": uid,
        "content": {
            "pubDate": "2024-05-01T18:00:00-04:00",
            "provider": {"displayName": "Example"},
            "title": "Company announcement",
            "canonicalUrl": {"url": "https://example.org/" + uid},
            "finance": {
                "premiumFinance": {"isPremiumNews": premium},
                "stockTickers": [{"symbol": ticker}],
            },
        },
    }


def test_latest_headlines_exclude_paid_and_unrelated_articles(monkeypatch):
    called = []

    def read(ticker, count, tab):
        called.append((ticker.ticker, count, tab))
        return [
            _article("free"),
            _article("other", "MSFT"),
            _article("paid", premium=True),
            _article("free"),
        ]

    monkeypatch.setattr(yf.Ticker, "get_news", read)
    result = data.headlines("us:stock:aapl", source="yahoo", limit=4).require_complete()
    assert called == [("AAPL", 4, "news")]
    assert result.meta["scope"] == "latest_snapshot"
    assert not result.coverage["US:STOCK:AAPL"]["history_complete"]
    assert result.frame.source_id.tolist() == ["free"]
    row = result.frame.iloc[0]
    assert row.published_at == pd.Timestamp("2024-05-01T22:00:00Z")
    assert row.url == "https://example.org/free" and row.publisher == "Example"
    assert row.instrument_id == "US:STOCK:AAPL"


def test_invalid_and_empty_yahoo_responses_are_failures(monkeypatch):
    article = _article("first")
    article["content"]["pubDate"] = "2024-05-03"
    monkeypatch.setattr(yf.Ticker, "get_news", lambda *a, **k: [article])
    with pytest.raises(data.DataError, match="timezone"):
        data.headlines("US:STOCK:AAPL", source="yahoo")
    monkeypatch.setattr(yf.Ticker, "get_news", lambda *a, **k: [])
    with pytest.raises(data.DataError, match="No verifiable"):
        data.headlines("US:STOCK:AAPL", source="yahoo")
    with pytest.raises(ValueError, match="limit"):
        data.headlines("US:ETF:SPY", source="yahoo", limit=0)


def _rss(day="Wed, 01 May 2024 18:00:00 GMT", uid="1"):
    return f"""<item><title>Statement {uid}</title><guid>{uid}</guid>
    <pubDate>{day}</pubDate><category>Monetary Policy</category>
    <link>https://www.federalreserve.gov/test{uid}.htm</link></item>"""


def _reply(xml):
    return SimpleNamespace(
        raise_for_status=lambda: None, content=f"<rss><channel>{xml}</channel></rss>".encode()
    )


def test_fed_feed_current_window_limit_and_batch_failure(monkeypatch):
    def get(url, timeout):
        if url.endswith("press_all.xml"):
            raise requests.Timeout()
        assert url == "https://www.federalreserve.gov/feeds/press_monetary.xml"
        return _reply(_rss() + _rss("Thu, 02 May 2024 16:30:00 GMT", "2"))

    monkeypatch.setattr(headlines.requests, "get", get)
    result = data.headlines(
        ["FED:PRESS", "fed:monetary"], source="fed", limit=1, allow_partial=True
    )
    assert result.issues[0]["subject"] == "FED:PRESS"
    assert result.frame.source_id.tolist() == ["2"]
    assert result.frame.iloc[0].published_at == pd.Timestamp("2024-05-02T16:30Z")
    with pytest.raises(data.IncompleteData):
        result.require_complete()
    with pytest.raises(data.DataError, match="Federal Reserve"):
        data.headlines("FED:PRESS", source="fed")
    with pytest.raises(data.UnsupportedQuery):
        data.headlines("US:ETF:SPY", source="fed")
    assert data.capabilities("fed", "headlines")[0]["history"] == "latest snapshot only"


@pytest.mark.parametrize(
    "xml", ["<broken>", _rss("invalid"), _rss() + _rss("Thu, 02 May 2024 10:00:00 GMT")]
)
def test_malformed_or_contradictory_feed_fails(monkeypatch, xml):
    monkeypatch.setattr(headlines.requests, "get", lambda *a, **k: _reply(xml))
    with pytest.raises(data.DataError):
        data.headlines("FED:MONETARY", source="fed")
