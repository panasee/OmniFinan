"""Offline configuration checks and explicitly requested single-feed probes."""

import os
from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

from . import queries
from .contracts import DataError, IncompleteData, MissingConfiguration, UnsupportedQuery


def _example(source: str, dataset: str, now: datetime) -> dict:
    # End after today so yfinance does not reuse an in-process historical response.
    # The Yahoo adapter retains only completed sessions. Allow a quarter for dividends.
    today = now.astimezone(ZoneInfo("America/New_York")).date()
    yahoo = dict(
        instruments="US:STOCK:AAPL",
        source="yahoo",
        start=(today - timedelta(days=120 if dataset == "actions" else 8)).isoformat(),
        end=(today + timedelta(days=1)).isoformat(),
    )
    # Give the exchange time to publish its latest statistics.
    end = now.replace(minute=0, second=0, microsecond=0) - timedelta(hours=2)
    hours = 24 if dataset == "funding" else 2
    recent = dict(start=(end - timedelta(hours=hours)).isoformat(), end=end.isoformat())
    perp = "BINANCE:PERP:BTC/USDT:USDT"
    if (source, dataset) == ("alpaca", "trades"):
        from .providers.us_market import schedule

        close = schedule(now - timedelta(days=10), now).market_close.iloc[-1]
        return dict(
            instruments="US:ETF:SPY",
            source=source,
            start=(close - timedelta(minutes=1)).isoformat(),
            end=close.isoformat(),
        )
    monthly = dict(series="FRED:UNRATE", start="2024-01-01", end="2024-04-01")
    return {
        ("binance", "bars"): dict(
            instruments="BINANCE:SPOT:BTC/USDT",
            source="binance",
            interval="1h",
            cache=False,
            **recent,
        ),
        ("binance", "funding"): dict(contracts=perp, **recent),
        ("binance", "open_interest"): dict(contracts=perp, interval="1h", **recent),
        ("yahoo", "bars"): dict(cache=False, **yahoo),
        ("alpaca", "bars"): dict(
            instruments="US:ETF:SPY",
            source="alpaca",
            interval="1m",
            cache=False,
            start=(today - timedelta(days=7)).isoformat(),
            end=today.isoformat(),
        ),
        ("yahoo", "actions"): yahoo,
        ("yahoo", "headlines"): dict(subjects="US:STOCK:AAPL", source="yahoo", limit=5),
        ("fed", "headlines"): dict(subjects="FED:PRESS", source="fed", limit=1),
        ("sec", "filings"): dict(
            issuer="0000320193", forms=["10-Q"], start="2024-05-01", end="2024-05-10"
        ),
        ("sec", "facts"): dict(
            issuer="0000320193",
            concepts=["us-gaap:NetIncomeLoss"],
            period="quarterly",
            start="2024-03-01",
            end="2024-04-01",
        ),
        ("fred", "macro"): dict(source="fred", **monthly),
        ("fred_csv", "macro"): dict(source="fred_csv", **monthly),
    }[source, dataset]


def _redact(value, secret):
    """Mask the configured value even in nested issue details."""
    if isinstance(value, dict):
        return {k: _redact(v, secret) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_redact(item, secret) for item in value]
    return value.replace(secret, "[redacted]") if isinstance(value, str) else value


def source_health(
    source: str | None = None, dataset: str | None = None, *, live: bool = False
) -> list[dict]:
    """Check local configuration or probe one explicit source and dataset.

    Offline status is unverified or missing_config. With live=True, a configured
    feed runs one sample query without the bar cache. Its status describes that
    sample only. Rows are null if no table was returned. No credentials are shown.
    """
    if not isinstance(live, bool):
        raise TypeError("live must be a boolean")
    if live and (not source or not dataset):
        raise ValueError("live=True requires both source and dataset")
    entries = queries.capabilities(source=source, dataset=dataset)
    if not entries or (live and len(entries) != 1):
        raise UnsupportedQuery(
            f"Unsupported source/dataset: {source}/{dataset}", source=source, dataset=dataset
        )

    now = datetime.now(UTC)
    rows = []
    for entry in entries:
        feed, kind, credential = entry["source"], entry["dataset"], entry["credential"]
        row = dict(
            source=feed,
            dataset=kind,
            credential=credential,
            checked_at=now.isoformat(),
            status="unverified",
            probe=None,
            rows=None,
            error=None,
        )
        rows.append(row)
        secrets = (
            [os.getenv(key, "").strip() for key in credential.split(",")] if credential else []
        )
        if not all(secrets):
            row["status"] = "missing_config"
            if live:
                row["error"] = MissingConfiguration(
                    f"Set {credential} to probe this source", source=feed, dataset=kind
                ).as_dict()
        elif live:
            row["probe"] = _example(feed, kind, now)
            try:
                result = getattr(queries, kind)(**row["probe"])
                row["rows"] = len(result.frame)
                result.require_complete()
                row["status"] = "ok" if row["rows"] else "empty"
            except DataError as exc:
                row["status"] = (
                    exc.code if isinstance(exc, (IncompleteData, MissingConfiguration)) else "error"
                )
                details = exc.as_dict()
                for secret in secrets:
                    details = _redact(details, secret)
                row["error"] = details
    return rows
