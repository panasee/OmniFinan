"""Retained option-chain feeds, valuation inputs and analytics."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

from ..symbols import is_non_option_equity_market_ticker, normalize_crypto_option_underlying


class OptionChainsMixin:
    def _unsupported_stock_option_payload(self, symbol: str, reason: str) -> dict[str, Any]:
        clean_symbol = str(symbol or "").strip().upper()
        return {
            "meta": {
                "source": "fixed_sources_unavailable",
                "asset_kind": "stock_option",
                "symbol": clean_symbol,
                "error": reason,
            },
            "data": [],
            "raw": {},
        }

    def _infer_contract_multiplier(self, symbol: str, contract_multiplier: float | None) -> float:
        if contract_multiplier is not None and contract_multiplier > 0:
            return float(contract_multiplier)
        s = str(symbol or "").strip().upper()
        if s in {".SPX", "SPX", "^SPX", "SPXW", ".NDX", "NDX", "^NDX", "NDXW"}:
            return 100.0
        return 100.0

    def _extract_latest_value(self, payload: dict[str, Any] | None, key: str) -> float | None:
        if not isinstance(payload, dict):
            return None
        series = payload.get("series", {}) if isinstance(payload.get("series"), dict) else {}
        item = series.get(key)
        if not isinstance(item, dict):
            return None
        latest = item.get("latest")
        if isinstance(latest, dict):
            val = latest.get("value")
            try:
                return float(val) if val is not None else None
            except Exception:
                return None
        obs = item.get("observations")
        if isinstance(obs, list) and obs:
            val = obs[-1].get("value") if isinstance(obs[-1], dict) else None
            try:
                return float(val) if val is not None else None
            except Exception:
                return None
        return None

    def _resolve_risk_free_rate(self, requested_rate: float | None) -> tuple[float, str]:
        if requested_rate is not None:
            return float(requested_rate), "input"

        try:
            macro = self.get_macro_indicators(force=False)
        except Exception:
            macro = None

        for key in ("us_treasury_2y", "us_treasury_10y"):
            val = self._extract_latest_value(macro, key)
            if val is not None:
                # Macro yields are usually in percent.
                rate = val / 100.0 if val > 1 else val
                return float(rate), f"macro:{key}"

        return 0.02, "fallback_default"

    def get_stock_option_chain(
        self,
        symbol: str,
        expiration: str | None = None,
        option_type: str | None = None,
        strike: float | None = None,
        min_dte: int | None = None,
        max_dte: int | None = None,
        snapshot_mode: str = "prev_close",
        snapshot_date: str | None = None,
        provider: str = "auto",
        force: bool = False,
        extra_params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if is_non_option_equity_market_ticker(symbol):
            return self._unsupported_stock_option_payload(
                symbol,
                "stock options are not supported for China A-share/HK equities in current providers",
            )
        routed_symbol = normalize_crypto_option_underlying(symbol)
        params = {
            "symbol": routed_symbol,
            "requested_symbol": symbol,
            "expiration": expiration,
            "type": option_type,
            "strike": strike,
            "min_dte": min_dte,
            "max_dte": max_dte,
            "snapshot_mode": snapshot_mode,
            "snapshot_date": snapshot_date,
            "provider": provider,
            "extra_params": extra_params or {},
        }
        if not force:
            hit = self.cache.get("stock_option_chain", params, ttl_seconds=self.ttl_seconds)
            if isinstance(hit, dict):
                return hit

        p = str(provider or "auto").strip().lower()
        if p not in {"auto", "moomoo"}:
            raise ValueError("stock options provider must be one of {'auto', 'moomoo'}")

        payload = self._get_moomoo_options_provider().get_stock_option_chain(
            symbol=routed_symbol,
            expiration=expiration,
            option_type=option_type,
            strike=strike,
            min_dte=min_dte,
            max_dte=max_dte,
            snapshot_mode=snapshot_mode,
            snapshot_date=snapshot_date,
            extra_params=extra_params,
        )
        self.cache.set("stock_option_chain", params, payload)
        return payload

    def get_futures_option_chain(
        self,
        symbol: str,
        expiration: str | None = None,
        option_type: str | None = None,
        strike: float | None = None,
        min_dte: int | None = None,
        max_dte: int | None = None,
        snapshot_mode: str = "prev_close",
        snapshot_date: str | None = None,
        provider: str = "auto",
        force: bool = False,
        extra_params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        routed_symbol = normalize_crypto_option_underlying(symbol)
        params = {
            "symbol": routed_symbol,
            "requested_symbol": symbol,
            "expiration": expiration,
            "type": option_type,
            "strike": strike,
            "min_dte": min_dte,
            "max_dte": max_dte,
            "snapshot_mode": snapshot_mode,
            "snapshot_date": snapshot_date,
            "provider": provider,
            "extra_params": extra_params or {},
        }
        if not force:
            hit = self.cache.get("futures_option_chain", params, ttl_seconds=self.ttl_seconds)
            if isinstance(hit, dict):
                return hit
        p = str(provider or "auto").strip().lower()
        if p not in {"auto", "moomoo"}:
            raise ValueError("futures options provider must be one of {'auto', 'moomoo'}")
        payload = {
            "meta": {
                "source": "fixed_sources_unavailable",
                "asset_kind": "futures_option",
                "symbol": routed_symbol,
                "requested_symbol": symbol,
                "error": "futures option chains are not supported in the current moomoo-only provider stack",
            },
            "data": [],
            "raw": {},
        }
        self.cache.set("futures_option_chain", params, payload)
        return payload

    def get_stock_option_chain_analytics(
        self,
        symbol: str,
        expiration: str | None = None,
        option_type: str | None = None,
        strike: float | None = None,
        min_dte: int | None = None,
        max_dte: int | None = None,
        snapshot_mode: str = "prev_close",
        snapshot_date: str | None = None,
        provider: str = "auto",
        force: bool = False,
        extra_params: dict[str, Any] | None = None,
        underlying_price: float | None = None,
        risk_free_rate: float | None = None,
        dividend_yield: float = 0.0,
        iv_history: list[float] | None = None,
        price_history: list[dict[str, Any]] | None = None,
        include_realized_vol: bool = True,
        hv_lookback_days: int = 20,
        contract_multiplier: float | None = None,
    ) -> dict[str, Any]:
        if is_non_option_equity_market_ticker(symbol):
            payload = self._unsupported_stock_option_payload(
                symbol,
                "stock options analytics are unavailable for China A-share/HK equities",
            )
            return {
                "meta": {**payload["meta"], "analytics_version": "options_analytics_v1"},
                "data": [],
                "raw": {},
                "analytics": {
                    "summary": {
                        "option_count": 0,
                        "enriched_count": 0,
                        "underlying_price": None,
                        "median_iv": None,
                        "iv_historical_percentile": None,
                    },
                    "surface": [],
                    "term_structure": [],
                    "skew_by_expiry": [],
                    "smile_by_expiry": [],
                    "max_pain": {"overall": None, "by_expiry": []},
                    "levels": {},
                    "implied_vs_realized": {},
                    "errors": [payload["meta"]["error"]],
                },
            }
        routed_symbol = normalize_crypto_option_underlying(symbol)
        params = {
            "symbol": routed_symbol,
            "requested_symbol": symbol,
            "expiration": expiration,
            "type": option_type,
            "strike": strike,
            "min_dte": min_dte,
            "max_dte": max_dte,
            "snapshot_mode": snapshot_mode,
            "snapshot_date": snapshot_date,
            "provider": provider,
            "extra_params": extra_params or {},
            "underlying_price": underlying_price,
            "risk_free_rate": risk_free_rate,
            "dividend_yield": dividend_yield,
            "contract_multiplier": contract_multiplier,
            "iv_history_len": len(iv_history) if isinstance(iv_history, list) else 0,
            "price_history_len": len(price_history) if isinstance(price_history, list) else 0,
            "include_realized_vol": include_realized_vol,
            "hv_lookback_days": hv_lookback_days,
            "analytics_version": "options_analytics_v1",
        }
        if not force:
            hit = self.cache.get("stock_option_chain_analytics", params, ttl_seconds=self.ttl_seconds)
            if isinstance(hit, dict):
                return hit

        payload = self.get_stock_option_chain(
            symbol=routed_symbol,
            expiration=expiration,
            option_type=option_type,
            strike=strike,
            min_dte=min_dte,
            max_dte=max_dte,
            snapshot_mode=snapshot_mode,
            snapshot_date=snapshot_date,
            provider=provider,
            force=force,
            extra_params=extra_params,
        )
        rows = payload.get("data", [])
        resolved_snapshot = snapshot_date or str(payload.get("meta", {}).get("snapshot_date") or "")
        hv_prices = price_history
        if include_realized_vol and not isinstance(hv_prices, list):
            try:
                end_dt = self._parse_date(resolved_snapshot) or date.today()
                # Pull enough bars to account for weekends/holidays.
                start_dt = end_dt - timedelta(days=max(hv_lookback_days * 3, 60))
                hv_prices = self._model_dump_list(
                    self.get_prices(
                        ticker=symbol,
                        start_date=self._date_to_str(start_dt),
                        end_date=self._date_to_str(end_dt),
                    )
                )
            except Exception:
                hv_prices = []
        resolved_risk_free_rate, risk_free_rate_source = self._resolve_risk_free_rate(risk_free_rate)
        resolved_contract_multiplier = self._infer_contract_multiplier(symbol, contract_multiplier)

        # Underlying spot resolution policy:
        # - Do NOT use options-provider injected underlying prices.
        # - Prefer OmniFinan price interfaces (get_prices) for latest close.
        # - During market hours, if daily close is stale (not today),
        #   use yfinance real-time quote for temporal consistency with option snapshot.
        resolved_underlying_price = underlying_price
        resolved_underlying_price_source: str | None = None
        if resolved_underlying_price is None:
            try:
                if isinstance(hv_prices, list) and hv_prices:
                    last = hv_prices[-1]
                    close_v = last.get("close")
                    if close_v is not None:
                        resolved_underlying_price = float(close_v)
                        resolved_underlying_price_source = f"prices:close@{last.get('time')}"
            except Exception:
                pass

        if resolved_underlying_price is None:
            try:
                end_dt = self._parse_date(resolved_snapshot) or date.today()
                start_dt = end_dt - timedelta(days=10)
                px_rows = self._model_dump_list(
                    self.get_prices(
                        ticker=symbol,
                        start_date=self._date_to_str(start_dt),
                        end_date=self._date_to_str(end_dt),
                        interval="1d",
                        force=False,
                    )
                )
                if px_rows:
                    last = px_rows[-1]
                    close_v = last.get("close")
                    if close_v is not None:
                        resolved_underlying_price = float(close_v)
                        resolved_underlying_price_source = f"prices:close@{last.get('time')}"
            except Exception:
                pass

        # If the latest close is not from today, try yfinance real-time quote
        # to stay temporally consistent with real-time option snapshots.
        if resolved_underlying_price is not None:
            try:
                today_str = date.today().strftime("%Y-%m-%d")
                src = resolved_underlying_price_source or ""
                # Extract date from source like "prices:close@2026-03-05"
                src_date = src.split("@")[-1][:10] if "@" in src else ""
                if src_date != today_str:
                    resolved_underlying_price, resolved_underlying_price_source = (
                        self._try_yfinance_realtime_price(symbol, resolved_underlying_price, resolved_underlying_price_source)
                    )
            except Exception:
                pass
        elif resolved_underlying_price is None:
            try:
                resolved_underlying_price, resolved_underlying_price_source = (
                    self._try_yfinance_realtime_price(symbol, None, None)
                )
            except Exception:
                pass

        analytics = self._compute_chain_analytics(
            rows if isinstance(rows, list) else [],
            underlying_price=resolved_underlying_price,
            risk_free_rate=resolved_risk_free_rate,
            dividend_yield=dividend_yield,
            snapshot_date=resolved_snapshot,
            price_history=hv_prices if isinstance(hv_prices, list) else [],
            iv_history=iv_history if isinstance(iv_history, list) else None,
            hv_lookback_days=hv_lookback_days,
            contract_multiplier=resolved_contract_multiplier,
        )

        result = {
            "meta": {
                **(payload.get("meta", {}) if isinstance(payload.get("meta"), dict) else {}),
                "analytics_version": "options_analytics_v1",
                "risk_free_rate": resolved_risk_free_rate,
                "risk_free_rate_source": risk_free_rate_source,
                "contract_multiplier": resolved_contract_multiplier,
                "underlying_price_source": resolved_underlying_price_source,
            },
            "data": rows if isinstance(rows, list) else [],
            "raw": payload.get("raw", {}) if isinstance(payload.get("raw"), dict) else {},
            "analytics": analytics,
        }
        self.cache.set("stock_option_chain_analytics", params, result)
        return result

    def get_futures_option_chain_analytics(
        self,
        symbol: str,
        expiration: str | None = None,
        option_type: str | None = None,
        strike: float | None = None,
        min_dte: int | None = None,
        max_dte: int | None = None,
        snapshot_mode: str = "prev_close",
        snapshot_date: str | None = None,
        provider: str = "auto",
        force: bool = False,
        extra_params: dict[str, Any] | None = None,
        underlying_price: float | None = None,
        risk_free_rate: float = 0.02,
        dividend_yield: float = 0.0,
        iv_history: list[float] | None = None,
        price_history: list[dict[str, Any]] | None = None,
        hv_lookback_days: int = 20,
    ) -> dict[str, Any]:
        routed_symbol = normalize_crypto_option_underlying(symbol)
        params = {
            "symbol": routed_symbol,
            "requested_symbol": symbol,
            "expiration": expiration,
            "type": option_type,
            "strike": strike,
            "min_dte": min_dte,
            "max_dte": max_dte,
            "snapshot_mode": snapshot_mode,
            "snapshot_date": snapshot_date,
            "provider": provider,
            "extra_params": extra_params or {},
            "underlying_price": underlying_price,
            "risk_free_rate": risk_free_rate,
            "dividend_yield": dividend_yield,
            "iv_history_len": len(iv_history) if isinstance(iv_history, list) else 0,
            "price_history_len": len(price_history) if isinstance(price_history, list) else 0,
            "hv_lookback_days": hv_lookback_days,
            "analytics_version": "options_analytics_v1",
        }
        if not force:
            hit = self.cache.get("futures_option_chain_analytics", params, ttl_seconds=self.ttl_seconds)
            if isinstance(hit, dict):
                return hit

        payload = self.get_futures_option_chain(
            symbol=routed_symbol,
            expiration=expiration,
            option_type=option_type,
            strike=strike,
            min_dte=min_dte,
            max_dte=max_dte,
            snapshot_mode=snapshot_mode,
            snapshot_date=snapshot_date,
            provider=provider,
            force=force,
            extra_params=extra_params,
        )
        rows = payload.get("data", [])
        analytics = self._compute_chain_analytics(
            rows if isinstance(rows, list) else [],
            underlying_price=underlying_price,
            risk_free_rate=risk_free_rate,
            dividend_yield=dividend_yield,
            snapshot_date=snapshot_date or str(payload.get("meta", {}).get("snapshot_date") or ""),
            price_history=price_history if isinstance(price_history, list) else [],
            iv_history=iv_history if isinstance(iv_history, list) else None,
            hv_lookback_days=hv_lookback_days,
        )

        result = {
            "meta": {
                **(payload.get("meta", {}) if isinstance(payload.get("meta"), dict) else {}),
                "analytics_version": "options_analytics_v1",
            },
            "data": rows if isinstance(rows, list) else [],
            "raw": payload.get("raw", {}) if isinstance(payload.get("raw"), dict) else {},
            "analytics": analytics,
        }
        self.cache.set("futures_option_chain_analytics", params, result)
        return result
