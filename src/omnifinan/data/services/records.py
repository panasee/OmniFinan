"""Date and record handling shared by the legacy service queries."""

from __future__ import annotations

from datetime import date, datetime
from typing import Any


class RecordsMixin:
    def _ticker_key(self, ticker: str) -> str:
        return ticker.upper().strip()

    def _model_dump_list(self, items: list[Any]) -> list[dict[str, Any]]:
        dumped: list[dict[str, Any]] = []
        for item in items:
            if hasattr(item, "model_dump"):
                dumped.append(item.model_dump())
            elif isinstance(item, dict):
                dumped.append(item)
        return dumped

    def _parse_date(self, value: Any) -> date | None:
        if not value:
            return None
        if isinstance(value, datetime):
            return value.date()
        if isinstance(value, date):
            return value
        if isinstance(value, str):
            head = value.strip()[:10]
            for fmt in ("%Y-%m-%d", "%Y%m%d"):
                try:
                    return datetime.strptime(head, fmt).date()
                except ValueError:
                    continue
        return None

    def _date_to_str(self, d: date) -> str:
        return d.strftime("%Y-%m-%d")

    def _parse_datetime(self, value: Any) -> datetime | None:
        if not value:
            return None
        if isinstance(value, datetime):
            return value
        if isinstance(value, date):
            return datetime.combine(value, datetime.min.time())
        if isinstance(value, str):
            text = value.strip()
            if not text:
                return None
            try:
                parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
                if parsed.tzinfo is not None:
                    return parsed.replace(tzinfo=None)
                return parsed
            except Exception:
                pass
            for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d", "%Y%m%d"):
                try:
                    return datetime.strptime(text[:19], fmt)
                except ValueError:
                    continue
        return None

    def _merge_records(self, existing: list[dict[str, Any]], incoming: list[dict[str, Any]], key_field: str):
        merged: dict[str, dict[str, Any]] = {}
        for row in existing:
            key = row.get(key_field)
            if key is not None:
                merged[str(key)] = row
        for row in incoming:
            key = row.get(key_field)
            if key is not None:
                merged[str(key)] = row
        return list(merged.values())

    def _sort_by_date(self, items: list[dict[str, Any]], date_field: str, descending: bool = False):
        return sorted(
            items,
            key=lambda x: self._parse_date(x.get(date_field)) or date.min,
            reverse=descending,
        )

    def _filter_by_date_range(
        self,
        items: list[dict[str, Any]],
        date_field: str,
        start_date: str | None,
        end_date: str | None,
    ) -> list[dict[str, Any]]:
        start = self._parse_date(start_date)
        end = self._parse_date(end_date)
        out: list[dict[str, Any]] = []
        for item in items:
            d = self._parse_date(item.get(date_field))
            if d is None:
                continue
            if start and d < start:
                continue
            if end and d > end:
                continue
            out.append(item)
        return out

    def _today_str(self) -> str:
        return datetime.now().strftime("%Y-%m-%d")

    def _cached_call(
        self,
        namespace: str,
        params: dict[str, Any],
        call_fn,
        *,
        cacheable: bool = True,
    ) -> Any:
        if cacheable:
            hit = self.cache.get(namespace, params, ttl_seconds=self.ttl_seconds)
            if hit is not None:
                return hit
        result = call_fn()
        if cacheable:
            self.cache.set(namespace, params, result)
        return result
