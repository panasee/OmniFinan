# OmniFinan YFinance Internal Unification Design

## Goal

Unify OmniFinan's scattered `yfinance` usage behind one internal adapter without changing the public `UnifiedDataService`, `unified_api`, CLI, or agent-facing response structures.

## Context

`omnifinan` currently uses `yfinance` in multiple places with different behavior:

- `src/omnifinan/data/providers/yfinance_provider.py` for price history
- `src/omnifinan/unified_api.py` for selected macro market series
- `src/omnifinan/data/providers/sec_edgar_provider.py` for market cap lookup
- `src/omnifinan/data/news.py` for company-name and asset-kind inference

This duplication creates inconsistent symbol normalization, fallback rules, field selection, error handling, and request volume. `FinceptTerminal` handles Yahoo access more centrally, with batching, symbol resolution, and market-oriented request shapes. The useful lesson is the concentration of Yahoo behavior, not the Qt/process shell around it.

## Scope

This design covers only internal refactoring of Yahoo Finance access.

Included:

- Add one internal Yahoo adapter under `src/omnifinan/data/providers/`
- Route existing direct `yfinance` call sites through that adapter
- Standardize symbol resolution and `fast_info` / `info` selection
- Add short-lived request caching inside the adapter for repeated Yahoo calls within OmniFinan workflows
- Prepare the adapter surface for future batched quote and sparkline support

Excluded:

- No change to macro fixed-source policy
- No change to current public provider factory names
- No new public CLI flags
- No Qt/DataHub/subprocess architecture
- No broad provider-framework rewrite

## Design

### 1. Internal Yahoo Adapter

Create `src/omnifinan/data/providers/yahoo_adapter.py` as the single internal integration point for Yahoo Finance behavior.

Responsibilities:

- Lazy import of `yfinance`
- Symbol normalization for Yahoo-compatible identifiers
- Reusable `Ticker(...)` access
- Price-history download
- Fast quote and market-cap lookup
- Lightweight company profile lookup
- Company name / asset-kind resolution support
- Yahoo news retrieval and normalization helpers
- Adapter-local request caching for repetitive calls

Non-responsibilities:

- No OmniFinan business aggregation
- No macro policy logic
- No integrated news scoring
- No external API formatting into OmniFinan response models beyond raw normalized Yahoo payloads

### 2. Adapter-First Call Graph

Refactor existing call sites to depend on the adapter instead of importing `yfinance` directly.

Target consumers:

- `YFinanceProvider`
- `SECEDGARProvider`
- `data.news`
- `unified_api._yfinance_fetch_series`

This preserves current external behavior while removing duplicated Yahoo-specific logic.

### 3. Data Strategy

Use a consistent field preference order:

- Quotes / realtime snapshots: prefer `fast_info`
- Price history and time series: use `download(...)` / history dataframes
- Profile and classification fields: use `info` only when the field is not available from faster paths

This reduces dependence on the slowest and least stable Yahoo surface.

### 4. Symbol Resolution

Introduce one Yahoo symbol resolution function inside the adapter.

Requirements:

- Reuse OmniFinan's existing normalization where possible
- Preserve support for crypto pairs, index aliases, futures, and FX tickers already handled in current code
- Add a small bounded fallback sequence for ambiguous bare symbols
- Return both the resolved Yahoo symbol and lightweight metadata needed by callers

This avoids each module inventing its own Yahoo symbol rules.

### 5. Cache Model

Use `DataCache` from OmniFinan with short-lived request entries for Yahoo-specific calls.

Suggested internal namespaces:

- `yahoo_quote_snapshot`
- `yahoo_company_profile`
- `yahoo_company_name`
- `yahoo_asset_kind`
- `yahoo_symbol_resolution`

Cache intent:

- Avoid repeated identical Yahoo hits inside one analysis flow
- Keep TTLs short enough that quote-like data stays fresh
- Leave existing dataset-level caches in `UnifiedDataService` unchanged

This complements, rather than replaces, current higher-level OmniFinan caching.

## Migration Steps

1. Add the internal adapter and its tests.
2. Switch `YFinanceProvider` to use the adapter for current behavior.
3. Switch SEC/EDGAR market-cap lookup to the adapter.
4. Switch `data.news` metadata resolution to the adapter.
5. Switch `_yfinance_fetch_series` to the adapter's history path.
6. Run targeted regression tests to confirm public output remains unchanged.

## Error Handling

- Keep current OmniFinan outward behavior: return empty lists, `None`, or existing macro error payloads where that is the established contract.
- Adapter methods should raise only when the caller already expects exception-based control flow.
- Prefer normalized "no data" results over leaking raw Yahoo exceptions upward.
- Log Yahoo failures at the adapter boundary so repeated errors are easier to trace.

## Testing

Primary regression focus:

- `tests/test_company_news_integration.py`
- `tests/test_data_cache.py`
- `tests/test_macro_source_policy.py`
- `tests/test_runtime_config.py`

Add new adapter-focused tests for:

- symbol resolution
- `fast_info` preference fallback
- repeated-call caching behavior
- MultiIndex history normalization if the adapter exposes a shared history-normalization helper

## Expected Outcome

After this refactor, OmniFinan should keep the same external API while gaining:

- fewer duplicated Yahoo requests
- more consistent fallback behavior
- cleaner future path for batch quote and sparkline features
- simpler replacement of Yahoo with another backend later
