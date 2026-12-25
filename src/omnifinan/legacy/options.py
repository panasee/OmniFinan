"""Retained option queries outside the core research workflow."""

from typing import Any, Literal

from ..data.symbols import normalize_crypto_option_underlying


def get_stock_option_chain(
    symbol: str,
    expiration: str | None = None,
    option_type: Literal["call", "put"] | None = None,
    strike: float | None = None,
    min_dte: int | None = None,
    max_dte: int | None = None,
    snapshot_mode: Literal["prev_close", "realtime"] = "prev_close",
    snapshot_date: str | None = None,
    provider: Literal["auto", "moomoo"] = "auto",
    extra_params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Fetch US stock option chain from the moomoo provider."""
    provider_name = str(provider or "auto").strip().lower()
    if provider_name not in {"auto", "moomoo"}:
        raise ValueError("provider must be one of {'auto', 'moomoo'}")
    from ..data.providers.moomoo_options_provider import MoomooOptionsProvider

    return MoomooOptionsProvider().get_stock_option_chain(
        symbol=symbol,
        expiration=expiration,
        option_type=option_type,
        strike=strike,
        min_dte=min_dte,
        max_dte=max_dte,
        snapshot_mode=snapshot_mode,
        snapshot_date=snapshot_date,
        extra_params=extra_params,
    )


def get_futures_option_chain(
    symbol: str,
    expiration: str | None = None,
    option_type: Literal["call", "put"] | None = None,
    strike: float | None = None,
    min_dte: int | None = None,
    max_dte: int | None = None,
    snapshot_mode: Literal["prev_close", "realtime"] = "prev_close",
    snapshot_date: str | None = None,
    provider: Literal["auto", "moomoo"] = "auto",
    extra_params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Futures option chain is unavailable in the current moomoo-only provider stack."""
    provider_name = str(provider or "auto").strip().lower()
    if provider_name not in {"auto", "moomoo"}:
        raise ValueError("futures options provider must be one of {'auto', 'moomoo'}")
    clean_symbol = normalize_crypto_option_underlying(symbol)
    return {
        "meta": {
            "source": "fixed_sources_unavailable",
            "asset_kind": "futures_option",
            "symbol": clean_symbol,
            "requested_symbol": symbol,
            "error": "futures option chains are not supported in the current moomoo-only provider stack",
        },
        "data": [],
        "raw": {},
    }
