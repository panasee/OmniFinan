"""Retained gamma-exposure estimates from stock option chains."""

from __future__ import annotations

import math
from datetime import date, datetime, timedelta, timezone
from typing import Any


class GammaExposureMixin:
    def get_stock_option_gex(
        self,
        symbol: str,
        expiration: str | None = None,
        gex_expiration: str | None = None,
        exp_date: str = "all",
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
        """Return estimated GEX summary for a stock/index option chain.

        GEX is estimated from Black-Scholes gamma and chain open interest.
        """
        resolved_expiration = gex_expiration if gex_expiration is not None else expiration

        analytics_payload = self.get_stock_option_chain_analytics(
            symbol=symbol,
            expiration=resolved_expiration,
            option_type=option_type,
            strike=strike,
            min_dte=min_dte,
            max_dte=max_dte,
            snapshot_mode=snapshot_mode,
            snapshot_date=snapshot_date,
            provider=provider,
            force=force,
            extra_params=extra_params,
            underlying_price=underlying_price,
            risk_free_rate=risk_free_rate,
            dividend_yield=dividend_yield,
            iv_history=iv_history,
            price_history=price_history,
            include_realized_vol=include_realized_vol,
            hv_lookback_days=hv_lookback_days,
            contract_multiplier=contract_multiplier,
        )
        summary = (((analytics_payload.get("analytics") or {}).get("summary")) or {})
        meta = analytics_payload.get("meta") or {}
        rows = analytics_payload.get("data") if isinstance(analytics_payload.get("data"), list) else []

        spot = float(summary.get("underlying_price") or 0.0)
        contract_mult = float(summary.get("contract_multiplier") or meta.get("contract_multiplier") or 100.0)
        risk_free = float(summary.get("risk_free_rate") or meta.get("risk_free_rate") or 0.02)

        # Build strike profile + term buckets from analytics enriched rows.
        # Using analytics.surface ensures GEX values are consistent with summary.
        def _norm_pdf(x: float) -> float:
            return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)

        surface = ((analytics_payload.get("analytics") or {}).get("surface")) or []

        # --- exp_date filter: restrict to specific expiration buckets ---
        _exp_date_input = (exp_date or "all").strip().lower()
        _exp_date_resolved: list[str] = []  # human-readable dates kept
        if _exp_date_input != "all" and surface:
            _tokens = [t.strip() for t in _exp_date_input.split("+") if t.strip()]

            # Build mapping: expiration_epoch (int) -> (dte_int, calendar_date)
            _exp_info: dict[int, tuple[int, date]] = {}
            for _e in surface:
                _exp_epoch = _e.get("expiration")
                _dte_val = _e.get("dte")
                if _exp_epoch is not None and _dte_val is not None:
                    _dte_int = int(round(float(_dte_val)))
                    try:
                        _ep_int = int(float(_exp_epoch))
                        _cal = datetime.fromtimestamp(_ep_int, tz=timezone.utc).date()
                    except Exception:
                        continue
                    _exp_info[_ep_int] = (_dte_int, _cal)

            _unique_dtes = sorted(set(v[0] for v in _exp_info.values()))

            def _is_third_friday(d: date) -> bool:
                return d.weekday() == 4 and 15 <= d.day <= 21

            _keep_epochs: set = set()
            _today = datetime.utcnow().date()

            for _tok in _tokens:
                if _tok == "0dte":
                    for _ep, (_d, _c) in _exp_info.items():
                        if _d <= 1:
                            _keep_epochs.add(_ep)
                elif _tok.endswith("dte"):
                    try:
                        _target = int(_tok.replace("dte", ""))
                    except ValueError:
                        continue
                    if _unique_dtes:
                        _closest = min(_unique_dtes, key=lambda d, t=_target: abs(d - t))
                        for _ep, (_d, _c) in _exp_info.items():
                            if _d == _closest:
                                _keep_epochs.add(_ep)
                elif _tok == "monthly":
                    _candidates = [(v[1], ep) for ep, v in _exp_info.items()
                                   if _is_third_friday(v[1]) and v[1] >= _today]
                    if _candidates:
                        _candidates.sort()
                        _nearest = _candidates[0][0]
                        for _cal, _ep in _candidates:
                            if _cal == _nearest:
                                _keep_epochs.add(_ep)
                elif _tok == "quarterly":
                    _candidates = [(v[1], ep) for ep, v in _exp_info.items()
                                   if _is_third_friday(v[1]) and v[1].month in (3, 6, 9, 12) and v[1] >= _today]
                    if _candidates:
                        _candidates.sort()
                        _nearest = _candidates[0][0]
                        for _cal, _ep in _candidates:
                            if _cal == _nearest:
                                _keep_epochs.add(_ep)

            def _to_ep_int(v: Any) -> int | None:
                try:
                    return int(float(v))
                except (TypeError, ValueError):
                    return None

            surface = [e for e in surface if _to_ep_int(e.get("expiration")) in _keep_epochs]
            rows = [r for r in rows if _to_ep_int(r.get("expiration")) in _keep_epochs]
            _exp_date_resolved = sorted(set(
                v[1].isoformat() for ep, v in _exp_info.items() if ep in _keep_epochs
            ))

        # Compute row counts after exp_date filtering.
        rows_total = len(rows)
        rows_usable = len(surface)
        quality = float(rows_usable / rows_total) if rows_total > 0 else 0.0

        net_by_strike: dict[float, float] = {}
        bucket_net = {"zero_dte": 0.0, "near_term_1w": 0.0, "long_term": 0.0}
        total_volume = 0.0
        total_abs_gex = 0.0
        net_gex_accum = 0.0
        call_gex_accum = 0.0
        put_gex_accum = 0.0
        total_vanna_exp = 0.0
        total_charm_exp = 0.0
        vanna_call_exp = 0.0
        vanna_put_exp = 0.0
        charm_call_exp = 0.0
        charm_put_exp = 0.0
        # (strike, iv, oi, dte_years, sign) for gamma-flip spot sweep
        gex_inputs: list[tuple[float, float, float, float, float]] = []

        # Accumulate total volume from raw rows (not in enriched surface).
        for r in rows:
            try:
                vol = float(r.get("volume")) if r.get("volume") is not None else None
            except Exception:
                continue
            if vol is not None and vol >= 0:
                total_volume += vol

        for e in surface:
            try:
                k = float(e["strike"])
                iv = float(e["iv"])
                oi = float(e["open_interest"])
                gamma_val = float(e["gamma"])
                dte_days = float(e["dte"])
                side = str(e["type"]).lower()
            except (KeyError, TypeError, ValueError):
                continue
            if k <= 0 or iv <= 0 or oi < 0 or spot <= 0:
                continue
            sign = 1.0 if side == "call" else -1.0
            gex = sign * gamma_val * oi * contract_mult * (spot**2) * 0.01
            net_gex_accum += gex
            if side == "call":
                call_gex_accum += gex
            else:
                put_gex_accum += gex
            t = max(dte_days / 365.0, 1.0 / 365.0)
            gex_inputs.append((k, iv, oi, t, sign))

            # Vanna/charm exposures from d1/d2 (need iv, strike, dte).
            d1 = (math.log(spot / k) + (risk_free + 0.5 * iv * iv) * t) / (iv * math.sqrt(t))
            d2 = d1 - iv * math.sqrt(t)
            pdf_d1 = _norm_pdf(d1)

            vanna = pdf_d1 * (-d2 / iv)
            vanna_exp = sign * vanna * oi * contract_mult * spot * 0.01

            charm = -pdf_d1 * (risk_free / (iv * math.sqrt(t)) - d2 / (2.0 * t))
            charm_exp = sign * charm * oi * contract_mult * spot * (1.0 / 365.0)

            total_vanna_exp += vanna_exp
            total_charm_exp += charm_exp
            if side == "call":
                vanna_call_exp += vanna_exp
                charm_call_exp += charm_exp
            else:
                vanna_put_exp += vanna_exp
                charm_put_exp += charm_exp
            total_abs_gex += abs(gex)
            net_by_strike[k] = net_by_strike.get(k, 0.0) + gex

            if dte_days <= 1.0:
                bucket_net["zero_dte"] += gex
            elif dte_days <= 7.0:
                bucket_net["near_term_1w"] += gex
            else:
                bucket_net["long_term"] += gex

        strikes = sorted(net_by_strike.keys())

        # Spot-sweep zero-gamma root (institutional-style): solve GEX(S') = 0 over a spot grid.
        def _net_gex_at_spot(test_spot: float) -> float:
            if test_spot <= 0:
                return 0.0
            total = 0.0
            for k, iv, oi, t, sign in gex_inputs:
                d1 = (math.log(test_spot / k) + (risk_free + 0.5 * iv * iv) * t) / (iv * math.sqrt(t))
                gamma = _norm_pdf(d1) / (test_spot * iv * math.sqrt(t))
                total += sign * gamma * oi * contract_mult * (test_spot**2) * 0.01
            return total

        gamma_flip_price = None
        if spot > 0 and gex_inputs:
            grid_min = spot * 0.7
            grid_max = spot * 1.3
            steps = 121
            grid = [grid_min + (grid_max - grid_min) * i / (steps - 1) for i in range(steps)]
            vals = [_net_gex_at_spot(sv) for sv in grid]

            for i in range(1, len(grid)):
                x0, y0 = grid[i - 1], vals[i - 1]
                x1, y1 = grid[i], vals[i]
                if y0 == 0:
                    gamma_flip_price = x0
                    break
                if y1 == 0:
                    gamma_flip_price = x1
                    break
                if y0 * y1 < 0:
                    gamma_flip_price = x0 + (0.0 - y0) * (x1 - x0) / (y1 - y0)
                    break

        zero_gamma_distance_pct = (
            abs(spot - float(gamma_flip_price)) / spot * 100.0 if gamma_flip_price is not None and spot > 0 else None
        )

        call_wall = max(strikes, key=lambda x: net_by_strike.get(x, 0.0)) if strikes else None
        put_wall = min(strikes, key=lambda x: net_by_strike.get(x, 0.0)) if strikes else None
        max_gamma_strike = max(strikes, key=lambda x: abs(net_by_strike.get(x, 0.0))) if strikes else None

        total_abs_bucket = sum(abs(v) for v in bucket_net.values())

        # Gamma concentration index: top-5 absolute strike GEX share.
        abs_vals = sorted((abs(v) for v in net_by_strike.values()), reverse=True)
        top5_abs = sum(abs_vals[:5])
        all_abs = sum(abs_vals)
        concentration_index = (top5_abs / all_abs) if all_abs > 0 else None

        def _pct(v: float) -> float | None:
            return (abs(v) / total_abs_bucket * 100.0) if total_abs_bucket > 0 else None

        # Approx OPEX-week flag: current week contains 3rd Friday.
        today = datetime.utcnow().date()
        first_day = today.replace(day=1)
        weekday_first = first_day.weekday()  # Mon=0
        first_friday = 1 + ((4 - weekday_first) % 7)
        third_friday = first_friday + 14
        opex_date = today.replace(day=third_friday)
        is_opex_week = (today - timedelta(days=today.weekday())) <= opex_date <= (today + timedelta(days=6 - today.weekday()))

        mean_iv = None
        iv_vals = [float(e["iv"]) for e in surface if e.get("iv") is not None]
        if iv_vals:
            mean_iv = sum(iv_vals) / len(iv_vals)

        net_gex = net_gex_accum
        call_gex_nominal = call_gex_accum
        put_gex_nominal = put_gex_accum
        put_share = (abs(put_gex_nominal) / (abs(call_gex_nominal) + abs(put_gex_nominal))) if (abs(call_gex_nominal) + abs(put_gex_nominal)) > 0 else None
        gamma_skew = (abs(put_gex_nominal) / abs(call_gex_nominal)) if abs(call_gex_nominal) > 0 else None
        gamma_purity = (net_gex / total_abs_gex) if total_abs_gex > 0 else None

        zero_dte_pct = _pct(bucket_net["zero_dte"])

        # Underlying dollar-volume proxy (20D avg) for GEX dominance checks.
        avg_underlying_dollar_volume_20d = None
        gex_to_underlying_dollar_volume_ratio = None
        try:
            end_dt = datetime.utcnow().date()
            start_dt = end_dt - timedelta(days=40)
            px_rows = self.get_prices(
                ticker=str(symbol).strip().upper(),
                start_date=start_dt.strftime("%Y-%m-%d"),
                end_date=end_dt.strftime("%Y-%m-%d"),
                interval="1d",
                force=False,
            )
            if isinstance(px_rows, list) and px_rows:
                notional_series: list[float] = []
                for pr in px_rows:
                    close_v = pr.get("close")
                    vol_v = pr.get("volume")
                    try:
                        close_f = float(close_v)
                        vol_f = float(vol_v)
                    except (TypeError, ValueError):
                        continue
                    if close_f > 0 and vol_f >= 0:
                        notional_series.append(close_f * vol_f)
                if notional_series:
                    tail = notional_series[-20:]
                    avg_underlying_dollar_volume_20d = sum(tail) / len(tail)
                    if avg_underlying_dollar_volume_20d > 0:
                        gex_to_underlying_dollar_volume_ratio = net_gex / avg_underlying_dollar_volume_20d
        except Exception:
            avg_underlying_dollar_volume_20d = None
            gex_to_underlying_dollar_volume_ratio = None

        if avg_underlying_dollar_volume_20d is None:
            # Fallback for indices where primary provider price history is empty/intermittent.
            try:
                hist = self._yahoo_adapter().download_history(
                    symbol,
                    period="3mo",
                    interval="1d",
                    auto_adjust=False,
                )
                if hist is not None and not hist.empty:
                    closes = None
                    vols = None
                    if getattr(hist.columns, "nlevels", 1) > 1:
                        sym_key = str(symbol).strip().upper()
                        if ("Close", sym_key) in hist.columns and ("Volume", sym_key) in hist.columns:
                            closes = hist[("Close", sym_key)].astype(float)
                            vols = hist[("Volume", sym_key)].astype(float)
                    else:
                        if "Close" in hist.columns and "Volume" in hist.columns:
                            closes = hist["Close"].astype(float)
                            vols = hist["Volume"].astype(float)
                    if closes is not None and vols is not None:
                        notionals = (closes * vols).dropna().tolist()
                        if notionals:
                            tail = notionals[-20:]
                            avg_underlying_dollar_volume_20d = sum(tail) / len(tail)
                            if avg_underlying_dollar_volume_20d > 0:
                                gex_to_underlying_dollar_volume_ratio = net_gex / avg_underlying_dollar_volume_20d
            except Exception:
                pass

        # Strike profile summary: top positive/negative GEX strikes, top/bottom IV contracts.
        sorted_positive = sorted(
            ((k, v) for k, v in net_by_strike.items() if v > 0),
            key=lambda x: x[1], reverse=True,
        )[:5]
        sorted_negative = sorted(
            ((k, v) for k, v in net_by_strike.items() if v < 0),
            key=lambda x: x[1],
        )[:5]
        top_positive_gex = [{"strike": float(k), "net_gex": float(v)} for k, v in sorted_positive]
        top_negative_gex = [{"strike": float(k), "net_gex": float(v)} for k, v in sorted_negative]

        iv_sorted = sorted(
            (e for e in surface if e.get("iv") is not None),
            key=lambda x: float(x["iv"]),
        )
        top_iv = [
            {"strike": float(e["strike"]), "type": e["type"], "iv": float(e["iv"]), "dte": float(e["dte"])}
            for e in iv_sorted[-5:]
        ][::-1]
        bot_iv = [
            {"strike": float(e["strike"]), "type": e["type"], "iv": float(e["iv"]), "dte": float(e["dte"])}
            for e in iv_sorted[:5]
        ]

        # base_data: P/C ratios from raw rows.
        call_rows = sum(1 for r in rows if str(r.get("side") or "").lower() == "call")
        put_rows = sum(1 for r in rows if str(r.get("side") or "").lower() == "put")
        call_oi_sum = 0.0
        put_oi_sum = 0.0
        call_vol_sum = 0.0
        put_vol_sum = 0.0
        strike_vals: list[float] = []
        expirations_set: set[str] = set()
        for r in rows:
            side = str(r.get("side") or "").lower()
            oi_v = r.get("openInterest")
            vol_v = r.get("volume")
            strike_v = r.get("strike")
            exp_v = r.get("expiration")
            try:
                oi_f = float(oi_v) if oi_v is not None else 0.0
                vol_f = float(vol_v) if vol_v is not None else 0.0
            except (TypeError, ValueError):
                oi_f = 0.0
                vol_f = 0.0
            if side == "call":
                call_oi_sum += oi_f
                call_vol_sum += vol_f
            elif side == "put":
                put_oi_sum += oi_f
                put_vol_sum += vol_f
            if strike_v is not None:
                try:
                    strike_vals.append(float(strike_v))
                except (TypeError, ValueError):
                    pass
            if exp_v is not None:
                expirations_set.add(str(exp_v))

        pc_ratio_oi = (put_oi_sum / call_oi_sum) if call_oi_sum > 0 else None
        pc_ratio_vol = (put_vol_sum / call_vol_sum) if call_vol_sum > 0 else None

        sym_upper = str(symbol).strip().upper()

        out: dict[str, Any] = {
            "base_data": {
                "symbol": sym_upper,
                "spot_price": spot,
                "rows_total": rows_total,
                "expirations_count": len(expirations_set),
                "put_call_ratio_oi": pc_ratio_oi,
                "put_call_ratio_volume": pc_ratio_vol,
            },
            "gex_data": {
                "metadata": {
                    "symbol": sym_upper,
                    "spot_price": spot,
                    "timestamp": datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "gamma_flip_price": float(gamma_flip_price) if gamma_flip_price is not None else None,
                    "data_quality": {
                        "rows_total": rows_total,
                        "rows_usable": rows_usable,
                        "quality_score": quality,
                        "mean_iv": mean_iv,
                    },
                },
                "aggregate_stats": {
                    "net_gex_nominal": net_gex,
                    "call_gex_nominal": call_gex_nominal,
                    "put_gex_nominal": put_gex_nominal,
                    "gex_to_volume_ratio": (float(net_gex) / total_volume) if total_volume > 0 else None,
                    "total_abs_gex": total_abs_gex,
                    "gamma_purity": gamma_purity,
                    "concentration_index": concentration_index,
                    "gamma_skew": gamma_skew,
                    "put_gex_share": put_share,
                    "avg_underlying_dollar_volume_20d": avg_underlying_dollar_volume_20d,
                    "gex_to_underlying_dollar_volume_ratio": gex_to_underlying_dollar_volume_ratio,
                },
                "key_levels": {
                    "gamma_flip_price": float(gamma_flip_price) if gamma_flip_price is not None else None,
                    "zero_gamma_distance_pct": float(zero_gamma_distance_pct) if zero_gamma_distance_pct is not None else None,
                    "call_wall": float(call_wall) if call_wall is not None else None,
                    "put_wall": float(put_wall) if put_wall is not None else None,
                    "max_gamma_strike": float(max_gamma_strike) if max_gamma_strike is not None else None,
                },
                "risk_profile": {
                    "vanna_exposure*": float(total_vanna_exp),
                    "charm_exposure*": float(total_charm_exp),
                    "vanna_call_exposure*": float(vanna_call_exp),
                    "vanna_put_exposure*": float(vanna_put_exp),
                    "charm_call_exposure*": float(charm_call_exp),
                    "charm_put_exposure*": float(charm_put_exp),
                    "is_opex_week": bool(is_opex_week),
                    "volatility_bias": "stabilizing" if net_gex >= 0 else "amplifying",
                },
                "term_structure": {
                    "zero_dte": {"net_gex": float(bucket_net["zero_dte"]), "pct": zero_dte_pct},
                    "near_term_1w": {"net_gex": float(bucket_net["near_term_1w"]), "pct": _pct(bucket_net["near_term_1w"])},
                    "long_term": {"net_gex": float(bucket_net["long_term"]), "pct": _pct(bucket_net["long_term"])},
                },
                "strike_profile_summary": {
                    "top_positive_gex_strikes": top_positive_gex,
                    "top_negative_gex_strikes": top_negative_gex,
                    "top_iv_contracts": top_iv,
                    "bot_iv_contracts": bot_iv,
                },
                "assumptions": {
                    "pricing_model": "Black-Scholes",
                    "greek_source": "chain iv + oi",
                    "method": "Black-Scholes gamma estimated from chain iv/oi",
                    "contract_multiplier": contract_mult,
                    "risk_free_rate": risk_free,
                    "risk_free_rate_source": meta.get("risk_free_rate_source"),
                    "expiration": resolved_expiration,
                    "exp_date_filter": _exp_date_input,
                    "exp_date_resolved": _exp_date_resolved if _exp_date_resolved else None,
                },
            },
            "debug": {
                "call_rows": call_rows,
                "put_rows": put_rows,
                "strike_min": min(strike_vals) if strike_vals else None,
                "strike_max": max(strike_vals) if strike_vals else None,
                "call_oi_sum": call_oi_sum,
                "put_oi_sum": put_oi_sum,
                "call_vol_sum": call_vol_sum,
                "put_vol_sum": put_vol_sum,
            },
        }
        return out
