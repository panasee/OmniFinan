"""Incremental price history, financial statements and market capitalization."""

from __future__ import annotations

import re
from datetime import date, datetime, timedelta
from typing import Any

from ..symbols import is_crypto_ticker, normalize_crypto_price_ticker


class MarketMixin:
    def _interval_to_timedelta(self, interval: str) -> timedelta:
        text = str(interval or "1d").strip().lower()
        m = re.fullmatch(r"(\d+)\s*(m|h|d|w|wk|mo|q|y)", text)
        if not m:
            return timedelta(days=1)
        n = int(m.group(1))
        unit = m.group(2)
        if unit == "m":
            return timedelta(minutes=n)
        if unit == "h":
            return timedelta(hours=n)
        if unit == "d":
            return timedelta(days=n)
        if unit in {"w", "wk"}:
            return timedelta(days=7 * n)
        if unit == "mo":
            return timedelta(days=30 * n)
        if unit == "q":
            return timedelta(days=90 * n)
        if unit == "y":
            return timedelta(days=365 * n)
        return timedelta(days=1)

    def get_prices(
        self,
        ticker: str,
        start_date: str | None,
        end_date: str | None,
        interval: str = "1d",
        force: bool = False,
    ):
        cache_ticker = normalize_crypto_price_ticker(ticker) if is_crypto_ticker(ticker) else ticker
        dataset_key = f"{self._ticker_key(cache_ticker)}__{interval}"
        stored = self.cache.get_dataset("prices", dataset_key) or []
        stored = self._sort_by_date(stored, "time")
        price_provider = self._get_crypto_provider() if is_crypto_ticker(ticker) else self.provider

        target_start = self._parse_date(start_date)
        target_end = self._parse_date(end_date or self._today_str())
        now_dt = datetime.now()
        refresh_window = self._interval_to_timedelta(interval) * 2

        fetch_chunks: list[list[dict[str, Any]]] = []
        if force or not stored:
            initial = price_provider.get_prices(ticker, start_date, end_date, interval=interval)
            fetch_chunks.append(self._model_dump_list(initial))
        else:
            first_date = self._parse_date(stored[0].get("time"))
            last_date = self._parse_date(stored[-1].get("time"))
            last_dt = self._parse_datetime(stored[-1].get("time"))
            should_refresh_latest = (
                force
                or last_dt is None
                or (now_dt - last_dt) > refresh_window
            )

            if target_start and first_date and target_start < first_date:
                backfill_end = first_date - timedelta(days=1)
                if target_start <= backfill_end:
                    backfill = price_provider.get_prices(
                        ticker=ticker,
                        start_date=self._date_to_str(target_start),
                        end_date=self._date_to_str(backfill_end),
                        interval=interval,
                    )
                    fetch_chunks.append(self._model_dump_list(backfill))

            if should_refresh_latest and target_end and last_date and target_end > last_date:
                append_start = last_date + timedelta(days=1)
                if append_start <= target_end:
                    append_rows = price_provider.get_prices(
                        ticker=ticker,
                        start_date=self._date_to_str(append_start),
                        end_date=self._date_to_str(target_end),
                        interval=interval,
                    )
                    fetch_chunks.append(self._model_dump_list(append_rows))

        for rows in fetch_chunks:
            if rows:
                stored = self._merge_records(stored, rows, key_field="time")
        stored = self._sort_by_date(stored, "time")
        if stored:
            self.cache.set_dataset("prices", dataset_key, stored)
        return self._filter_by_date_range(stored, "time", start_date, end_date)

    def get_financial_metrics(
        self,
        ticker: str,
        end_date: str | None,
        period: str = "ttm",
        limit: int = 1,
        force: bool = False,
    ):
        dataset_key = f"{self._ticker_key(ticker)}__{period}"
        stored = self.cache.get_dataset("financial_metrics", dataset_key) or []
        stored = self._sort_by_date(stored, "report_period", descending=True)

        eligible = self._filter_by_date_range(stored, "report_period", None, end_date)
        latest_report_date = self._parse_date(stored[0].get("report_period")) if stored else None
        stale_financial = (
            latest_report_date is None
            or (date.today() - latest_report_date).days > 30
        )
        if force or stale_financial or len(eligible) < limit:
            fetch_limit = max(limit, len(stored) + max(limit, 5))
            fetched = self._model_dump_list(
                self.provider.get_financial_metrics(
                    ticker=ticker,
                    end_date=end_date,
                    period=period,
                    limit=fetch_limit,
                )
            )
            if fetched:
                stored = self._merge_records(stored, fetched, key_field="report_period")
                stored = self._sort_by_date(stored, "report_period", descending=True)
                self.cache.set_dataset("financial_metrics", dataset_key, stored)
                eligible = self._filter_by_date_range(stored, "report_period", None, end_date)

        return eligible[:limit]

    def get_line_items(self, ticker: str, period: str = "ttm", limit: int = 10, force: bool = False):
        dataset_key = f"{self._ticker_key(ticker)}__{period}"
        stored = self.cache.get_dataset("line_items", dataset_key) or []
        stored = self._sort_by_date(stored, "report_period", descending=True)
        latest_report_date = self._parse_date(stored[0].get("report_period")) if stored else None
        stale_line_items = (
            latest_report_date is None
            or (date.today() - latest_report_date).days > 30
        )
        if force or stale_line_items or len(stored) < limit:
            fetch_limit = max(limit, len(stored) + max(limit, 5))
            fetched = self._model_dump_list(
                self.provider.search_line_items(
                    ticker=ticker,
                    period=period,
                    limit=fetch_limit,
                )
            )
            if fetched:
                stored = self._merge_records(stored, fetched, key_field="report_period")
                stored = self._sort_by_date(stored, "report_period", descending=True)
                self.cache.set_dataset("line_items", dataset_key, stored)
        return stored[:limit]

    def get_market_cap(self, ticker: str, end_date: str | None):
        params = {"ticker": ticker, "end_date": end_date}
        return self._cached_call(
            "market_cap",
            params,
            lambda: self.provider.get_market_cap(ticker=ticker, end_date=end_date),
        )
