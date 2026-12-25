"""Company news and insider-trade queries."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

from ...data_models import MarketType


class CompanyEventsMixin:
    def _merge_news_records(
        self,
        existing: list[dict[str, Any]],
        incoming: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        merged: dict[str, dict[str, Any]] = {}

        def _news_key(item: dict[str, Any]) -> str | None:
            url = item.get("url")
            if url:
                return f"url::{url}"
            title = item.get("title", "")
            dt = item.get("date", "")
            if title or dt:
                return f"title_date::{title}::{dt}"
            return None

        for row in existing:
            key = _news_key(row)
            if key:
                merged[key] = row
        for row in incoming:
            key = _news_key(row)
            if key:
                merged[key] = row
        return list(merged.values())

    def _detect_market(self, ticker: str) -> MarketType:
        from ...unified_api import detect_market, normalize_ticker

        return detect_market(normalize_ticker(ticker))

    def _merge_insider_records(
        self,
        existing: list[dict[str, Any]],
        incoming: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        merged: dict[str, dict[str, Any]] = {}

        def _trade_key(item: dict[str, Any]) -> str:
            return "|".join(
                str(item.get(k, ""))
                for k in ("filing_date", "transaction_date", "insider_name", "shares_traded")
            )

        for row in existing:
            merged[_trade_key(row)] = row
        for row in incoming:
            merged[_trade_key(row)] = row
        return list(merged.values())

    def get_company_news(
        self,
        ticker: str,
        start_date: str | None = None,
        end_date: str | None = None,
        limit: int = 10,
    ):
        dataset_key = self._ticker_key(ticker)
        market = self._detect_market(ticker)
        stored = self.cache.get_dataset("company_news_raw", dataset_key) or []
        stored_updated_at = self.cache.get_dataset_updated_at("company_news_raw", dataset_key)
        stored = self._sort_by_date(stored, "date", descending=True)

        target_end = self._parse_date(end_date or self._today_str())
        if not stored:
            fetched = self._fetch_company_news_raw(
                ticker=ticker,
                market=market,
                start_date=start_date,
                end_date=end_date,
                limit=max(limit, 30),
            )
            if fetched:
                stored = self._merge_news_records(stored, fetched)
                stored_updated_at = None
        else:
            newest = self._parse_date(stored[0].get("date"))
            oldest = self._parse_date(stored[-1].get("date"))
            recently_refreshed = (
                stored_updated_at is not None and (datetime.now() - stored_updated_at) <= timedelta(hours=24)
            )

            if newest and target_end and newest < target_end and not recently_refreshed:
                update_start = newest + timedelta(days=1)
                if update_start <= target_end:
                    updates = self._fetch_company_news_raw(
                        ticker=ticker,
                        market=market,
                        start_date=self._date_to_str(update_start),
                        end_date=self._date_to_str(target_end),
                        limit=max(limit * 3, 30),
                    )
                    if updates:
                        stored = self._merge_news_records(stored, updates)
                        stored_updated_at = None

            wanted_start = self._parse_date(start_date)
            if wanted_start and oldest and wanted_start < oldest and not recently_refreshed:
                backfill_end = oldest - timedelta(days=1)
                if wanted_start <= backfill_end:
                    backfill = self._fetch_company_news_raw(
                        ticker=ticker,
                        market=market,
                        start_date=self._date_to_str(wanted_start),
                        end_date=self._date_to_str(backfill_end),
                        limit=max(limit * 3, 30),
                    )
                    if backfill:
                        stored = self._merge_news_records(stored, backfill)
                        stored_updated_at = None

        stored = self._sort_by_date(stored, "date", descending=True)
        if stored and stored_updated_at is None:
            self.cache.set_dataset("company_news_raw", dataset_key, stored)
            stored_updated_at = self.cache.get_dataset_updated_at("company_news_raw", dataset_key)

        filtered = self._filter_by_date_range(stored, "date", start_date, end_date)
        filtered = self._sort_by_date(filtered, "date", descending=True)
        integrated_key = f"{dataset_key}__{start_date or 'none'}__{end_date or 'none'}__{limit}"
        cached_integrated = self.cache.get_dataset("company_news_integrated", integrated_key)
        integrated_updated_at = self.cache.get_dataset_updated_at("company_news_integrated", integrated_key)
        if (
            cached_integrated
            and integrated_updated_at is not None
            and stored_updated_at is not None
            and integrated_updated_at >= stored_updated_at
        ):
            return cached_integrated
        integrated = self._integrate_news_rows(
            ticker=ticker,
            market=market,
            rows=filtered,
            limit=limit,
        )
        dumped = self._model_dump_list(integrated)
        if dumped:
            self.cache.set_dataset("company_news_integrated", integrated_key, dumped)
        return dumped

    def get_insider_trades(
        self,
        ticker: str,
        end_date: str,
        start_date: str | None = None,
        limit: int = 1000,
    ):
        dataset_key = self._ticker_key(ticker)
        stored = self.cache.get_dataset("insider_trades", dataset_key) or []
        stored = self._sort_by_date(stored, "filing_date", descending=True)

        target_end = self._parse_date(end_date)
        if not stored:
            fetched = self._model_dump_list(
                self.provider.get_insider_trades(
                    ticker=ticker,
                    end_date=end_date,
                    start_date=start_date,
                    limit=limit,
                )
            )
            if fetched:
                stored = self._merge_insider_records(stored, fetched)
        else:
            newest = self._parse_date(stored[0].get("filing_date"))
            if newest and target_end and newest < target_end:
                append_start = newest + timedelta(days=1)
                if append_start <= target_end:
                    updates = self._model_dump_list(
                        self.provider.get_insider_trades(
                            ticker=ticker,
                            end_date=end_date,
                            start_date=self._date_to_str(append_start),
                            limit=limit,
                        )
                    )
                    if updates:
                        stored = self._merge_insider_records(stored, updates)

        stored = self._sort_by_date(stored, "filing_date", descending=True)
        if stored:
            self.cache.set_dataset("insider_trades", dataset_key, stored)

        filtered = self._filter_by_date_range(stored, "filing_date", start_date, end_date)
        filtered = self._sort_by_date(filtered, "filing_date", descending=True)
        return filtered[:limit]
