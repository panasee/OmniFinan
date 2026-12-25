"""Current headline snapshots. Feed inclusion does not prove historical availability."""

from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from urllib.parse import urlsplit
from xml.etree import ElementTree

import pandas as pd
import requests

from ..contracts import DataError, UnsupportedQuery

FED_FEEDS = {
    "FED:PRESS": "https://www.federalreserve.gov/feeds/press_all.xml",
    "FED:MONETARY": "https://www.federalreserve.gov/feeds/press_monetary.xml",
}


def _headline(uid, title, publisher, url, published, category):
    if not all(isinstance(x, str) and x.strip() for x in (uid, title, publisher, url)):
        raise DataError("Missing headline ID, title, publisher or URL")
    link = urlsplit(url)
    if link.scheme not in {"http", "https"} or not link.hostname:
        raise DataError(f"Invalid headline link for {uid}")
    if pd.isna(published) or published.tzinfo is None:
        raise DataError(f"Missing timezone-aware publication time for {uid}")
    return dict(
        source_id=uid.strip(),
        title=title.strip(),
        publisher=publisher.strip(),
        url=url.strip(),
        published_at=published.astimezone(UTC),
        category=category,
    )


def _fed(subject: str) -> list[dict]:
    try:
        response = requests.get(FED_FEEDS[subject], timeout=20)
        response.raise_for_status()
        root = ElementTree.fromstring(response.content)
        return [
            _headline(
                item.findtext("guid"),
                item.findtext("title"),
                "Federal Reserve Board",
                item.findtext("link"),
                parsedate_to_datetime(item.findtext("pubDate")),
                item.findtext("category"),
            )
            for item in root.findall("./channel/item")
        ]
    except (requests.RequestException, ElementTree.ParseError, TypeError, ValueError) as exc:
        raise DataError(f"Invalid or unavailable Federal Reserve feed for {subject}") from exc


def yahoo_headlines(symbol: str, limit: int) -> pd.DataFrame:
    import yfinance as yf
    from curl_cffi.requests import RequestsError
    from yfinance.exceptions import YFException

    try:
        items = yf.Ticker(symbol).get_news(count=limit, tab="news")
    except (YFException, RequestsError, requests.RequestException, OSError, ValueError) as exc:
        raise DataError(f"Yahoo headlines failed for {symbol}") from exc
    rows = []
    try:
        for item in items:
            content = item["content"]
            finance = content.get("finance") or {}
            if (finance.get("premiumFinance") or {}).get("isPremiumNews"):
                continue
            tags = finance.get("stockTickers")
            if tags and not any(tag["symbol"] == symbol for tag in tags):
                continue
            rows.append(
                _headline(
                    item["id"],
                    content["title"],
                    content["provider"]["displayName"],
                    content["canonicalUrl"]["url"],
                    datetime.fromisoformat(content["pubDate"]),
                    content.get("contentType"),
                )
            )
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        raise DataError(f"Malformed Yahoo headline for {symbol}") from exc
    return _snapshot(rows, symbol, limit)


def fetch_headlines(subject: str, source: str, limit: int) -> pd.DataFrame:
    if source == "fed" and subject in FED_FEEDS:
        return _snapshot(_fed(subject), subject, limit)
    if source == "yahoo" and subject.startswith("US:"):
        return yahoo_headlines(subject.split(":")[-1], limit)
    raise UnsupportedQuery(f"No {source} headline feed for {subject}")


def _snapshot(rows, subject, limit):
    if not rows:
        raise DataError(f"No verifiable recent headlines for {subject}")
    frame = pd.DataFrame(rows).drop_duplicates()
    if frame["source_id"].duplicated().any():
        raise DataError(f"Conflicting headline IDs for {subject}")
    return frame.sort_values(["published_at", "source_id"], ascending=[False, True]).head(limit)
