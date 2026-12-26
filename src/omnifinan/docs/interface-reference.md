# Data and research reference

## Public queries in 1.0.0

Import `from omnifinan import data, research`. These interfaces are independent of models, the former workflow and the optional legacy providers. All public data methods accept one identifier or a sequence.

| Query | Selection and result |
|---|---|
| `data.bars(instruments, source=..., start=..., end=...)` | Half-open session dates or UTC-aligned Binance intraday windows. Rows contain instrument_id, source, source_id, fetched_at, interval, price_basis, bar_start, exclusive bar_end, session_date, OHLC, volume, volume_unit, quote_volume, currency, is_final. |
| `data.actions(instruments, start=..., end=...)` | Yahoo dividends, splits and capital gains by ex_date. announced_at is unknown. |
| `data.filings(issuer, forms=["8-K", "10-Q"], start=..., end=..., as_of=...)` | Window on filed_date. Optional inclusive cutoff on accepted_at. Returns accession, period_end and SEC URL. |
| `data.facts(issuer, concepts=["us-gaap:NetIncomeLoss"], start=..., end=..., period="quarterly", as_of=...)` | Window on period end. Filter by EDGAR acceptance before selecting the latest revision. Period can be all, instant, quarterly (80–100 days) or annual (350–380 days). Uses entity-wide facts only. |
| `data.macro("FRED:A191RL1Q225SBEA", start=..., end=..., as_of="2024-05-15")` | Observation dates and real-time vintages. No intraday estimate. Request `versions="all"` on macro or facts to inspect all visible revisions. Default is latest_visible. |
| `data.funding(contracts, start=..., end=...)` | Actual Binance perpetual settlements, rate_decimal, mark_price where reported and settlement_currency. Use each actual settled_at. |
| `data.open_interest(contracts, interval="1h", start=..., end=...)` | Recent perpetual observations, quantity and notional with units. The public endpoint covers the latest month. |

Queries expect ISO date strings or dates. Only Binance accepts offset-aware intraday boundaries. Start is inclusive and end exclusive. The SEC information cutoff is an aware instant or end of day in New York. FRED uses a completed vintage date. A date window is independent of this cutoff. Future cutoffs are rejected. SEC and FRED use `SEC_USER_AGENT` and `FRED_API_KEY` respectively. Use `source="fred_csv"` for keyless latest observations only. Missing publication history cannot be reconstructed by changing the end date.

### Normalization and price basis

- `US:STOCK:AAPL` and `US:ETF:SPY` use `source="yahoo"`. Daily bars use the NYSE regular session calendar, including early closes. Default split_adjusted preserves Yahoo's historical OHLC. dividend_adjusted applies Adj Close / Close to all OHLC. Volume stays in shares. The close times volume approximation is not supplied as traded notional.
- `BINANCE:SPOT:BTC/USDT` and `BINANCE:PERP:ETH/USDT:USDT` use `source="binance"`. UTC sessions. Both BTC and ETH support spot and USDT perpetuals. Default trade, with mark and index available for perpetuals. Mark and index volumes are null. Inspect `data.capabilities("binance", "bars")` for the interval list.
- For SEC use a 10-digit CIK, for example `"0000320193"`. A ticker maps to the current company only. Bare concepts default to us-gaap.

### Minute OHLCV

Use calendar dates with exclusive end for US equities. The NYSE calendar handles DST, holidays and early closes. Only completed minutes count. For a full session use a historical date after the close. A normal session has 390 minutes. The 13:00 Eastern close has 210.

```python
from omnifinan import data

window = dict(start="2026-12-22", end="2026-12-25", interval="1m")
symbols = ["US:ETF:QQQ", "US:ETF:SPY", "US:STOCK:MSTR", "US:ETF:IBIT"]
us = data.bars(symbols, source="alpaca", cache=True, **window).require_complete()
btc = data.bars("BINANCE:SPOT:BTC/USDT", source="binance", **window).require_complete()
```

- Alpaca uses [historical SIP](https://docs.alpaca.markets/us/v1.4.2/docs/market-data-faq) with raw prices. Configure `APCA_API_KEY_ID` and `APCA_API_SECRET_KEY` locally. The last requested bar start must be at least 15 minutes old. An overly recent query fails without switching to IEX. Check configuration with `data.source_health("alpaca", "bars")`.
- Use an external cache directory or set `OMNIX_PATH` outside the checkout for `cache=True`. Keep credentials outside the checkout and task parameters. Alpaca groups instruments with identical missing ranges and follows page tokens across symbol boundaries. Repeated queries reuse validated raw bars. Refresh replaces only the requested window on complete retrieval. Older exact-window files stay untouched. A failed request is never retried automatically.
- Use `session="pre"` from 04:00 Eastern to the regular open or `session="post"` from the scheduled close to 20:00 Eastern. These are analysis windows, including after early closes. Dates follow New York across UTC midnight. No-print minutes can be common. Default strict coverage rejects gaps. For inspection, pass `allow_partial=True` and inspect coverage and issues. Never assume a missing minute has zero volume. Each session has its own cache.
- Yahoo uses the 1m chart feed with split-adjusted prices. Short recent windows are preferable. Access limits, missing bars and zero volume can prevent complete retrieval. Yahoo caches use exact date windows. US minute and SIP trade HTTP calls are serialized per source within a process, spaced at least 60 seconds apart. A 401, 403 or 429 pauses the source for at least 15 minutes.
- For an existing IBKR connector response call `data.ibkr_minutes("US:ETF:QQQ", snapshot, start="2026-12-22", end="2026-12-25")`. Pass the structured Last response from one regular-session ONE_MIN query. Check the contract mapping separately. The response carries neither contract identity nor a volume unit. The validator selects requested minutes, preserves reported volume and raises on gaps. No account connection is made.
- US minutes must have positive, finite, consistent OHLC and positive whole volume. A zero cannot establish trading activity under this policy, even on illiquid instruments. For Yahoo and Alpaca, `allow_partial=True` exposes usable rows, gaps and `rejected_ohlcv` when available. Gaps prevent cache writes. No price filling or volume imputation. Complete coverage alone does not verify venue coverage, trade filters or corrections. Compare volumes on identical timestamps before changing feeds.
- Binance spot includes 24 hours per UTC date. Compare by `bar_start` after checking both grids. For BTC/USDT, `volume` is BTC and `quote_volume` is USDT.

### SIP trade conditions

```python
prints = data.trades("US:ETF:QQQ", start="2026-12-22T19:57:00Z",
                     end="2026-12-22T19:58:00Z").require_complete().frame
contingent_size = prints.loc[prints.is_contingent, "size"].sum()
```

Pass timezone-aware timestamps for a short half-open interval ending at least 15 minutes ago. The result contains one row per print, UTC timestamp, price, size in shares, trade ID, exchange and tape. The pipe-separated `conditions` preserve the original codes. `condition_labels` describes selected flags and maps unrecognized ones to `other`. `is_special` means at least one condition beyond a regular sale. `is_contingent` covers 7 or V, counting a print carrying both only once. These flags do not implement all [SIP aggregation rules](https://docs.alpaca.markets/us/docs/market-data-faq). A raw size sum can differ from reported bar volume. Trade events have no expected fixed cadence and do not use the bar cache.

### Validation and storage

`DataResult` contains frame, meta, coverage, issues and require_complete(). The default fails on a provider error or a known gap. `allow_partial=True` permits successful members alongside explicit failures. An entirely failed batch raises. Scheduled bars and open interest are checked against expected timestamps. Irregular events use the source response and have no assumed fixed cadence. Coverage is not a guarantee of the upstream universe. Do not treat an empty event list as proof that no real-world events occurred.

An optional bar cache stores source, market, product, price basis, interval and session separately. Use `cache=True` for `OMNIX_PATH/omnifinan/datasets/bars_v2` or an explicit root for `<root>/datasets/bars_v2`. Binance fills missing intervals. Yahoo daily bars refresh the combined cached and requested history on extension to keep adjustments consistent. Cached completed bars have no TTL. Use `refresh=True` to check corrections. Other new endpoints query the selected source directly. Earlier datasets remain separate.

### Batch execution and evidence

- `data.source_health()` checks configuration locally. `unverified` means no query ran, and `missing_config` identifies the environment variable to configure. `live=True` requires one specific source and dataset. It issues a sample query with the bar cache disabled, unless configuration is missing. Check `checked_at`, `probe`, `rows`, `status` and `error`. A sample can return `ok`, `empty`, `incomplete` or `error`. A feed may use multiple HTTP requests for one sample.
- `data.plan_bars` accepts the same identifiers, dates, interval, session, price basis, cache and refresh options as `data.bars`. It reads the calendar and any requested cache without writes or provider calls. The default `min_bars=1` can be increased for lookbacks. Twenty-bar returns need 21 closes. A MACD signal requires 34. `expected` counts completed bars per subject. `can_query` indicates that the local checks passed. The plan cannot detect provider outages, delistings or missing sessions in unfetched data.
- `subjects` lists the cache status, existing rows and missing count per valid identifier. `network_subjects` lists the identifiers that would require network access under the chosen mode. Check `issues` even when this list is empty. A plan is a snapshot. The query rechecks the cache before reading.
- All public batch queries take `workers=1` by default. Use a positive integer to bound concurrent subject reads. Identifiers are normalized and duplicates rejected before any fetch. Results, coverage and issues follow request order. Requests already in flight can finish after a strict failure. Keep workers low enough to respect upstream rate limits. There are no automatic retries or substitutions.
- Set `cache_only=True` and supply a bar cache to prohibit provider access. This mode performs no writes and cannot be combined with `refresh=True`. A holiday can have zero expected rows and an empty complete response. Check your minimum history separately. A missing or incomplete cache is a `CacheMiss`. Malformed stored data raises `CacheError`. With partial results enabled, each affected subject is reported explicitly.
- For each successful symbol, `coverage[symbol]["cache"]` records `status`, `reused_rows` and `fetched_rows`. Status is `disabled`, `no_sessions`, `miss`, `hit`, `extended` or `refreshed`. The fetch count includes all downloaded rows, including older rows fetched again when Yahoo refreshes the full adjusted history. The reuse count is restricted to the returned window.
- `data.DataError.as_dict()` and partial-query issues expose `code`, `reason`, `hint` and the applicable source, dataset and subject. Codes are `unsupported`, `missing_config`, `source_error`, `cache_miss`, `cache_error` and `incomplete`. When no subject succeeds, the raised `IncompleteData` includes individual issues. Invalid Python arguments still raise `TypeError` or `ValueError`.

`catalog.summarize(result, inputs={"bars": history}, parameters={"periods": 20})` adds optional `provenance`. Each named input must be a `DataResult`. The summary includes metadata, coverage, issues, completeness, row count, UTC fetch-time bounds and SHA-256 of the normalized JSON content. The digest covers every row in order, including rows outside the preview. Column order, row index and `fetched_at` are excluded. Identical observations can have different retrieval histories. This is computed at summary time, so use the original unmodified input and declare intermediate filters. The caller supplies the relationship between inputs and outputs. Include only non-sensitive JSON parameters. No files are written.

### Agent discovery and result previews

`from omnifinan import catalog` loads the public data and research interfaces. Call `catalog.describe()` for the full function map or `catalog.describe("research.validate_factor")` for a single signature, parameter types, required flags, defaults and result fields. Query entries include supported sources. This is local discovery and does not check live availability. Consult `notes` before executing a function. The field retains the full usage instructions after the short `summary`, including cutoff and execution conventions.

`catalog.summarize(result, limit=5)` accepts a DataFrame, DataResult, MonitorResult, ValidationResult, WalkForwardResult, RegimeResult or SignalStudyResult. The returned dictionary preserves each table's named index, column list, total row count, missing and infinite counts, diagnostics, truncation flag and first rows. Set `limit=0` for metadata only. DataResult includes full coverage and issues regardless of the limit. Nulls serialize as JSON null and infinite values as signed strings. Use the original frames for calculations.

### Research

`research.returns(frame, periods=20)` retains warm-up rows. `research.relative_strength(frame, benchmark, periods=20)` sorts the latest aligned excess return. `research.breadth(frame)` counts advances, unchanged and declines. `research.event_returns(frame, event_at, periods=1)` reports the entry and exit instants and forward return. For single-instrument, ordered data use `omnifinan.analysis.technical`. Valuation functions in `research` use explicit units and scenario inputs.

The older factor windows below have **inclusive** end_date bounds. Generated forward labels carry their own end dates. Evaluation excludes labels beyond the cutoff. Backtest dates come from the return panel, and omitted rebalance days carry the last full target snapshot. The model starts in cash. The benchmark averages all supplied returns including zero. Cash flows and trading costs from weight drift, funding and borrowing are not inferred. Sharpe uses arithmetic returns and zero risk-free rate.

### Batch technical indicators

`research.technical_indicators(bars, window=20, period=14, include_obv=True)` appends columns to complete, final bars ordered by instrument and time. It retains input row labels. Within an instrument, price basis and any supplied source, interval and currency must be present and consistent. The same checks apply to returns and factor studies. For OBV, supply nonnegative volume in consistent units. Use `include_obv=False` for mark and index prices.

| Fields | First eligible bar | Convention |
| --- | --- | --- |
| `sma`, `ema`, `bb_upper`, `bb_lower` | window | Recursive EMA from the first close. Bands use two sample standard deviations. |
| `atr` | period | Simple mean of true ranges, starting with high minus low. |
| `rsi`, `plus_di`, `minus_di` | period + 1 | Simple rolling gains and losses for RSI. Adjusted exponential means with span equal to period for DI. |
| `adx` | 2 × period | Adjusted exponential mean of the directional index. |
| `macd`, `macd_signal`, `macd_hist` | 26, 34, 34 | Recursive 12/26 EMAs, 9-bar signal, histogram equal to line minus signal. |
| `obv` | 1 | Starts at zero. |

The current bar counts. A missing indicator is named in either `warmup` (too little history) or `undefined` (for example a flat RSI). Preserve those distinctions in summaries.

`research.price_structure(bars, windows=(5, 20, 60))` emits one row per instrument, close and lookback. A 20-bar level uses the lowest low and highest high of the **previous** 20 bars. The first eligible close is bar 21. `vs_support` and `vs_resistance` are fractional distances. A close equal to either level does not cross it. `prior_trend` spans the 19 changes inside that range. `relative_volume` compares current volume with the preceding mean. Inspect `status` and `volume_reason` independently, since prices can be ready when volume is absent. Windows count bars at their supplied frequency.

## Research workflows

### Monitoring, headlines and events

`research.market_monitor(bars, window=20, annualization=252, thresholds=None)` accepts a single aligned daily universe. Supply at least window + 2 completed closes. Use 365 for daily crypto. The trailing baseline ends on the preceding bar. `metrics` contains the current one-day return, its z-score, volume divided by prior mean volume, annualized prior sample volatility, close relative to the prior high and a flag for close above the prior mean. Zero denominators yield undefined ratios and cannot trigger a rule. `internals` holds breadth and the fraction above that mean. `hits` has a row per instrument, day and matched rule. Thresholds accept `>`, `>=`, `<`, `<=` on numeric metrics. No default threshold is applied.

`data.headlines("US:STOCK:AAPL", source="yahoo", limit=10)` and `data.headlines("FED:MONETARY", source="fed", limit=5)` return a latest snapshot. `FED:PRESS` selects the broader [Federal Reserve release feed](https://www.federalreserve.gov/feeds/feeds.htm). The limit is per subject. Yahoo stories marked premium and explicit ticker mismatches are excluded. A ticker feed can include stories about several issuers. The API retrieves metadata only. Publisher, URL, source ID, reported publication time and fetch time remain distinct. A successful snapshot has `history_complete=False`. Historical coverage and immediate availability at publication are unverified.

`data.filings` exposes `item_codes` and `results_item`. For 8-K or 8-K/A records with item information, this flag checks for [SEC Item 2.02](https://www.sec.gov/files/form8-k.pdf). An absent item field or another form gives an unknown flag. Check the original filing and release before inferring when results first became public.

`research.event_study(bars, events, time_col=..., periods=1, benchmark=None)` measures each event against each instrument. Use a distinct `source_id` and a timezone-aware `published_at`, `accepted_at` or caller-supplied `event_at`. A date-only FRED vintage cannot supply this clock. The benchmark must share the trading grid, quote currency and price basis. Excess return is the simple return less the benchmark return. Events outside usable history retain `missing_pre_event` or `missing_post_event` status. Inspect `overlaps` within each instrument before aggregating. Overlap does not establish that two headlines describe the same event.

### Liquidity and crypto

```python
from omnifinan import data, research

dates = dict(start="2024-04-01", end="2024-05-23")
series = data.macro(
    ["FRED:WALCL", "FRED:WDTGAL", "FRED:RRPONTSYD"], source="fred_csv", **dates,
).require_complete()
weekly = research.us_liquidity(series.frame)
prices = data.bars("US:ETF:SPY", source="yahoo", **dates).require_complete()
for lag in (0, 1, 4):
    pairs = research.liquidity_comparison(weekly, prices.frame, lag_weeks=lag)
    valid = pairs.loc[pairs.paired]
    print(lag, len(valid))
    print(valid[["observation_date", "return_date", "prior_bar_end", "bar_end",
                 "change_1w_bn", "asset_return_1w"]])
```

The descriptive proxy uses Wednesday [Fed assets](https://fred.stlouisfed.org/series/WALCL) less [Treasury deposits](https://fred.stlouisfed.org/series/WDTGAL) less [overnight reverse repos](https://fred.stlouisfed.org/series/RRPONTSYD). The first two series convert from millions to billions of dollars. Use the Wednesday TGA level. Do not substitute a weekly average. Missing legs invalidate the level and adjacent changes. If a holiday causes a missing observation, inspect `coverage` and `issues` on an explicit partial query. Recompute with FRED versions and `as_of` for historical cutoffs. `available_date` and `change_available_date` record the latest required vintage dates. CSV leaves these unknown. Same-week asset returns use Wednesday session labels and retain actual close times. These descriptive comparisons may involve data published after those closes.

Pass a nonnegative integer `lag_weeks` to compare the three series with a later **one-week** return. For a change ending Wednesday t, lag 1 uses closes at t and t+1 week. Lag 4 uses t+3 and t+4 weeks. Missing closes leave the pair invalid. Where supplied, the snapshot cutoff excludes later return dates. Omit the parameter to retain the original same-week columns. Pass 0 to also see `return_date` and `lag_weeks`. Compare valid counts and common observation dates before interpreting differences. Only `us_transmission` adds Treasury yields to this comparison.

```python
from datetime import UTC, datetime, timedelta
from omnifinan import data, research

end = datetime.now(UTC).replace(minute=0, second=0, microsecond=0) - timedelta(hours=2)
window = dict(start=end - timedelta(days=3), end=end)
spot, perp = "BINANCE:SPOT:BTC/USDT", "BINANCE:PERP:BTC/USDT:USDT"
quotes = data.bars([spot, perp], source="binance", interval="1h", **window).require_complete()
settled = data.funding(perp, **window).require_complete()
interest = data.open_interest(perp, interval="1h", **window).require_complete()
print(research.perp_basis(quotes.frame).tail(1))
print(research.funding_history(settled.frame, window=5).tail(1))
print(research.open_interest_changes(interest.frame).tail(1))
panel = research.perp_crowding(
    quotes.frame, settled.frame, interest.frame, window=24, funding_window=3,
)
print(panel[["bar_end", "perp_quote_share", "oi_to_perp_volume", "status", "oi_reason"]].tail())
```

Basis is perpetual trade close divided by matched spot trade close minus one. Funding preserves actual settlements and elapsed hours. Set `max_gap` only for a verified settlement schedule. Open interest reports fractional changes in base-asset quantity and USDT notional separately. Percentiles use the previous `window` values per contract, count ties by half and stay missing until enough history exists. None of these proxies establishes leverage or position direction.

`perp_crowding` aligns by contract using events at or before each UTC close. Basis and OI percentiles have a separate history from funding percentiles, which count actual settlements. Reusing a settlement across bars does not increase its sample count. `perp_quote_share` measures the perpetual share of combined USDT turnover. `oi_to_perp_volume` divides OI quantity by one bar of perpetual base-asset volume. Compare equal bar durations. The default `max_funding_age="9h"` is adjustable. OI expires at the next expected sample. An exclusive query end can leave the last close without fresh OI. Keep `funding_reason`, `oi_reason`, observation times and ages when reporting incomplete rows.

### Company flows and valuation

```python
from omnifinan import data, research

cutoff = "2024-05-03T20:00:00Z"
facts = data.facts(
    "0000320193", start="2022-01-01", end="2024-05-01",
    concepts=[
        "RevenueFromContractWithCustomerExcludingAssessedTax", "GrossProfit",
        "OperatingIncomeLoss", "NetIncomeLoss",
        "NetCashProvidedByUsedInOperatingActivities",
        "PaymentsToAcquirePropertyPlantAndEquipment",
    ],
    period="all", versions="all", as_of=cutoff,
).require_complete()
flows = research.quarterly_flows(facts.frame, as_of=cutoff)
ratios = research.financial_ratios(flows)
print(ratios[["period_end", "net_margin", "cash_conversion", "free_cash_flow", "issues"]])
trends = research.earnings_trends(flows)
print(trends[["period_end", "prior_period_end", "revenue_yoy", "net_income_yoy",
              "cash_conversion_yoy_change", "trend_available_at"]].tail())
```

This example needs `SEC_USER_AGENT`. Select the issuer's actual revenue tag. `Revenues` and `SalesRevenueNet` are also supported. The calculation keeps issuer, monetary unit and concept separate. It prefers reported quarters, then compatible cumulative differences. Annual less three contiguous quarters can derive the fourth quarter. An incompatible revision or incomplete sequence yields reasons in `quarter_reason` or `ttm_reason`. TTM needs four consecutive quarters spanning 350–380 days. Inspect `quarter_sources` and `ttm_sources` for filing accessions. SEC acceptance times are used as evidence of availability. If an earlier cumulative amount is revised, the later total must be confirmed at or after the revision to support subtraction. An unchanged total in a new filing counts as a confirmation. Without that evidence, the dependent quarter has reason `prefix_revised_after_total`.

`financial_ratios` accepts a single cutoff. For P/E, P/S and free cash flow yield supply `market_cap={(issuer_id, period_end, unit): amount}` using the exact row keys, ISO period end and a market value known at that cutoff. No implicit share count, FX conversion or current price lookup occurs. Cash conversion is operating cash flow divided by positive net income. Free cash flow subtracts reported nonnegative PP&E payments from operating cash flow. Missing inputs and invalid denominators are identified by metric in `issues`.

`earnings_trends` retains these TTM results and adds single-quarter comparisons. Five consecutive quarters must use the same concept and currency. Both fiscal endpoints and starts must be 350–380 days apart across the year. Check reporting lengths when a quarter has 14 weeks. Growth requires a positive prior-year base. A `net_margin_yoy_change` of 0.01 means one percentage point. Check `quarter_inputs`, `prior_quarter_inputs`, their source mappings and `trend_available_at`. A positive TTM free cash flow and the same explicit market value enable `price_to_fcf`. The library cannot verify when an external market value was known.

#### External SEC facts

Call `research.quarterly_flows` directly with a pandas DataFrame. Read `catalog.describe("research.quarterly_flows")["notes"]` for the required columns and complete list of supported tags. Keep one row per filing, company-wide concept and reporting span. Keep all revisions and repeated confirmations.

| Columns | Input convention |
| --- | --- |
| `issuer_id`, `accession` | Stable issuer string (use the zero-padded CIK to match SEC data) and the filing accession string. |
| `taxonomy`, `concept`, `dimensions` | Use `"us-gaap"`, a bare tag such as `"Revenues"` and a null dimension. Exclude segment amounts, per-share metrics and point-in-time balances. |
| `unit`, `value` | Three uppercase currency letters and a finite numeric amount. Expand figures published in thousands or millions to base currency units. Use the same scale for market cap. Keep PP&E payments nonnegative. |
| `period_start`, `period_end` | Inclusive `YYYY-MM-DD` strings for the actual amount reported. A year-to-date amount starts on the first day of the fiscal year. The SEC query itself filters period ends in `[start, end)`. |
| `available_at` | Timezone-aware SEC acceptance timestamp for that accession. Convert to UTC using the recorded offset. A filing date alone cannot establish intraday availability. |

This offline example uses synthetic amounts and filing identifiers. The first half includes the first quarter. The later total becomes visible five minutes after the comparison cutoff.

```python
import pandas as pd
from omnifinan import research

facts = pd.DataFrame(
    [
        ("2024-03-31", 100_000_000, "example-q1", "2024-04-24T20:05:00Z"),
        ("2024-06-30", 260_000_000, "example-h1", "2024-07-24T20:05:00Z"),
    ],
    columns=["period_end", "value", "accession", "available_at"],
).assign(
    issuer_id="0000000001", taxonomy="us-gaap", concept="Revenues",
    dimensions=None, unit="USD", period_start="2024-01-01",
)
before = research.quarterly_flows(facts, as_of="2024-07-24T20:00:00Z")
assert before.period_end.tolist() == ["2024-03-31"]
q2 = research.quarterly_flows(facts, as_of="2024-07-24T20:05:00Z").iloc[-1]
assert q2.quarter_method == "cumulative_difference"
assert q2.period_start == "2024-04-01" and q2.quarter_value == 160_000_000
assert set(q2.quarter_sources) == {"example-q1", "example-h1"}
```

A date-only `as_of` includes the entire New York day. For a decision at market close, supply its exact timestamp and recompute at each cutoff. A directly reported quarter spans 80–100 days inclusive. Cumulative half-year, nine-month and annual totals span 160–200, 240–300 and 350–380 days respectively. Subtraction requires a matching prefix with the same start and a remainder of 80–100 days.

### Macro revisions and cross-market timing

```python
from omnifinan import data, research

history = data.macro(
    "FRED:UNRATE", start="2023-01-01", end="2024-06-01",
    versions="all", as_of="2024-06-03",
)
snapshot = research.macro_snapshot(history.frame, as_of="2024-05-15")
changes = research.macro_changes(history.frame, as_of="2024-05-15")
prices = data.bars(
    "US:ETF:SPY", source="yahoo", start="2024-05-01", end="2024-06-01",
).require_complete()
aligned = research.macro_at_open(prices.frame, history)
print(aligned[["bar_start", "macro_cutoff", "observation_date", "vintage_date", "value", "status"]])
```

Historical vintages require `FRED_API_KEY`. Both ends of a vintage interval are inclusive. Without `as_of`, the snapshot uses the maximum supplied vintage end. For each macro change the numerator and base are taken from the same snapshot. Use `mom`, `qoq` and `yoy` for fractions and the corresponding `*_diff` columns for native units. Missing calendar periods stay missing. For percentage rates a one-unit difference is one percentage point. `rate_spread(frame, long_id, short_id)` returns long minus short in basis points. Unmatched observation dates retain a missing spread. For CSV examples see the repository README.

`macro_at_open` needs the full FRED result with `versions="all"`. It uses the last completed Chicago date before each bar open and selects the latest period both observed and visible by then. A revision of an older period cannot replace a newer observation. Status is `visible`, `no_visible_observation`, `missing_value` or `outside_vintage`. An expired observation has no usable value. Check observation age separately. The alignment cannot prove intraday publication or historical availability of adjusted market prices.

### US cycle and weekly market comparisons

```python
from omnifinan import data, research

span = dict(start="2023-01-01", end="2025-01-01")
levels = data.macro(["FRED:INDPRO", "FRED:CPIAUCSL"], source="fred_csv", **span)
cycle = research.us_cycle(levels.require_complete().frame, months=3)
print(cycle.tail(1))

ids = ["FRED:DGS10", "FRED:DGS2", "FRED:WALCL", "FRED:WDTGAL", "FRED:RRPONTSYD"]
macro = data.macro(ids, source="fred_csv", allow_partial=True, **span)
for key in ids:
    coverage = macro.coverage[key]
    if not coverage["complete"] and not coverage.get("null_observations"):
        raise ValueError(macro.issues)
print(macro.issues)
spy = data.bars("US:ETF:SPY", source="yahoo", **span).require_complete()
weeks = research.us_transmission(macro.frame, spy.frame, lag_weeks=1)
pairs = weeks.loc[weeks.paired, ["dgs2_change_bps", "spread_change_bps",
                                  "change_1w_bn", "asset_return_1w"]]
print(len(pairs), len(weeks))
print(pairs.corr()["asset_return_1w"])
```

`us_cycle` compares year-over-year fractional changes of seasonally adjusted [industrial production](https://fred.stlouisfed.org/series/INDPRO) and [CPI](https://fred.stlouisfed.org/series/CPIAUCSL). A rise from −3% to −2% produces a change of +1 percentage point and momentum `rising`. The index still fell year over year. For a three-month comparison the earliest eligible result is month 16. The calculation needs the exact four endpoints of each series. It preserves missing months and rejects mixed index bases within a series. These indicators do not provide official recession dates.

`us_transmission` adds changes in [10-year](https://fred.stlouisfed.org/series/DGS10) and [2-year](https://fred.stlouisfed.org/series/DGS2) Treasury yields and the 10Y minus 2Y spread to the Wednesday liquidity calculation. A lag of one pairs the change ending this Wednesday with the return from this Wednesday to next Wednesday. A lag of four shifts the same one-week return by four weeks. `observation_date` and `return_date` are the respective endpoints. Missing Wednesdays invalidate adjacent changes. Inspect the number of complete pairs and align samples before comparing lags.

Both examples use latest revisions. For a single historical snapshot, query `source="fred", versions="all"` and pass the same `as_of` date to the research function. Repeat for each cutoff. `available_date` on the cycle and `macro_available_date` on the weekly panel include revisions to prior inputs. Neither date verifies publication before a particular trade. The paired returns are outcomes. A lagged correlation cannot establish causation.

### Screening, rotation and validation

- `screen_market(bars, members, benchmark, periods=20, min_return=None, min_excess=None)` uses the last N+1 benchmark closes. Pass a mapping of instrument IDs to sector labels. Ranking covers eligible names before inclusive thresholds. A missing name or lookback gap has a reason and no score. If using partial data, check benchmark coverage and provider issues first.
- `sector_rotation(bars, members, benchmark, periods=20)` requires a complete panel. Each sector return averages the member returns over the full window. Breadth counts positive members over all members. A positive rank change means the sector improved since the previous session. Labels and membership are fixed by the caller.
- `sector_breadth(bars, members, benchmark, periods=20)` retains those ranks and adds median return, population standard deviation, the fraction beating the benchmark, the fraction above the prior mean and counts of new closing highs and lows. All comparisons are strict. The benchmark is excluded. Use `dict.fromkeys(members, "all")` for a single aggregate across the supplied names.
- `validate_factor(bars, score_col=..., split_date=...)` uses daily bars on one calendar. Preselect a built-in score such as `ret_5` or supply a numeric column known by each close. The split date belongs to the second sample. With lag L ≥ 2, a signal on t fills and incurs costs on t+L−1, first earning a return on t+L. External scores can start at the first close. The last close has no new trade or forced liquidation.
- `ValidationResult.summary` uses separately compounded sample returns. The cost-free benchmark equally weights every input instrument. `cost_sum` sums cost fractions. `daily` and `targets` retain the continuous position history across the split. `labels` measure entry-to-horizon returns and exclude windows crossing the split. Report `ic_days` with rank IC. Constant cross sections have undefined correlations. Adjust annualization to the market and state costs, universe and lag. No automatic fitting or parameter search occurs.

### Research plans

Use `tasks.schema()` for the version 1 plan or `tasks.schema("research.walk_forward")` for one step. The Draft 2020-12 schema covers the public data queries and tabular research functions. Each step has a unique ID beginning with an ASCII letter, followed by letters, digits, underscores or hyphens. Supply numbers, strings, booleans, arrays, objects and null in `params`. Use integer tokens for integer fields. Pass `market_cap` as a list of records with `issuer_id`, `period_end`, `unit` and numeric `value`. Each key must be unique.

Use `inputs` for previous outputs. Table inputs accept a query's frame or a DataFrame. An optional `instruments` list selects exact `instrument_id` values in original row order. All requested IDs must exist. For `macro_at_open.history`, pass the whole macro query. For `regime_performance.study`, pass a validation or walk-forward step. The example below reuses one Yahoo query for two branches and keeps SPY separate.

```python
from omnifinan import tasks

sectors = {
    "US:STOCK:AAPL": "Tech", "US:STOCK:MSFT": "Tech",
    "US:STOCK:BAC": "Banks", "US:STOCK:JPM": "Banks",
}
spy = "US:ETF:SPY"
stock_input = {"step": "prices", "instruments": list(sectors)}
plan = {"version": 1, "steps": [
    {"id": "prices", "call": "data.bars", "params": {
        "instruments": [*sectors, spy], "source": "yahoo",
        "price_basis": "dividend_adjusted", "start": "2024-01-01", "end": "2025-01-01"}},
    {"id": "scores", "call": "research.composite_factor", "inputs": {"bars": stock_input},
     "params": {"weights": {"ret_5": 2, "volatility_20": -1}, "sectors": sectors}},
    {"id": "study", "call": "research.walk_forward", "inputs": {"bars": {"step": "scores"}},
     "params": {"train_sessions": 63, "test_sessions": 21, "execution_lag": 2, "cost_rate": 0.001,
                "candidates": {"five": {"score_col": "ret_5"},
                               "wide": {"score_col": "ret_5", "quantile": 0.5},
                               "mix": {"score_col": "composite_score"}}}},
    {"id": "regimes", "call": "research.regime_performance",
     "inputs": {"study": {"step": "study"}, "reference": {"step": "prices", "instruments": [spy]}},
     "params": {"window": 20, "vol_threshold": 0.15}},
    {"id": "signals", "call": "research.signal_study", "inputs": {"bars": stock_input},
     "params": {"signal": "breakout", "window": 20, "periods": 5}},
]}

print(tasks.validate(plan))
job = tasks.run(plan, limit=3)
print(job.results["study"].summary)
print(job.report["steps"]["regimes"]["sources"])
charts = [
    {"step": "study", "table": "daily", "x": "session_date", "y": "equity",
     "title": "Selected rules after costs"},
    {"step": "study", "table": "daily", "x": "session_date", "y": "drawdown",
     "title": "Drawdown from the running peak"},
]
html = tasks.render_html(job, title="Four US stocks in 2024", charts=charts)
```

The [direct Python version](#comparing-factor-rules-across-time) explains execution and sample limits. To combine tables, supply two or more references instead of one. For the [SPY and BTC comparison](#cross-market-lead-and-lag), name the two query steps `spy` and `btc` and use this step.

```json
{"id":"moves","call":"research.lead_lag",
 "inputs":{"bars":[{"step":"spy"},{"step":"btc"}]},
 "params":{"reference":"US:ETF:SPY","alignment":"us_close","lags":[-1,0,1]}}
```

Concatenation preserves the supplied sequence and resets row numbers. Tables must have matching columns. For `lead_lag` only, the runner selects the required close, timing and market metadata across feeds. It never fills gaps or converts currencies.

- `validate` checks JSON structure, types, nonempty subject lists, required arguments and earlier references offline. Source restrictions, column compatibility, calendars and numerical conditions remain runtime checks. A failed step stops the run. Inspect `TaskError.as_dict()` for diagnostics. A step validation error includes a zero-based `step_index`. Invalid command-line arguments return `invalid_arguments` on stderr.
- `run` shares identical data calls within one batch. Parameter object key order is ignored. Array order matters. Explicit and omitted defaults can produce separate calls. Treat shared results as read-only. Use `cache=directory, cache_only=True` for offline bar replay. Other feeds require an online run. A plan cannot set paths, import code or enable caching.
- Ask for `allow_partial=True` only to inspect gaps. A failed member blocks downstream calculations. Published macro nulls can pass through with an incomplete-source flag. A headline snapshot carries no assurance of historical coverage. Check diagnostic reasons before treating a missing value as a data defect.
- Save `json.dumps(plan, allow_nan=False)` and `json.dumps(job.report, allow_nan=False)` with the HTML in a caller-selected directory. The report records supplied parameters, input links, original source IDs, normalized row hashes, fetch bounds and coverage. The hashes omit fetch times and the row index. Replaying changed provider history can give different hashes.
- `limit` controls the first rows displayed per table. Set it high enough to show all ranks, or inspect the native result directly. HTML displays floats to eight significant digits with exact values in the cell titles. Even at zero, counts cover the full sample and charts use the native tables. Use `frame` for a query or DataFrame, or the result field name for a study. Choose a unique date or timestamp column or named index for x and a numeric y. Naive dates use UTC. Nulls break the line. Missing dates with no row are not inferred.
- For macro queries, compare the requested window with `first_observation` and `last_observation` under each series in `job.report["sources"][step_id]["coverage"]`. A CSV export can omit an empty boundary row. Request a wider window if you need to check the boundary. An absent date differs from a published null.

The command line accepts a UTF-8 plan file or stdin (`-`). Successful commands print one JSON document. Plan and execution failures return a nonzero exit code with diagnostic JSON on stderr.

```sh
python -m omnifinan.tasks schema research.walk_forward
python -m omnifinan.tasks validate plan.json
python -m omnifinan.tasks run plan.json --cache /path/to/cache --cache-only --limit 3
```

### Financial charts

Use the `plot` extra from this checkout. Check source coverage first. The renderer reads complete tables, performs no provider requests and returns bytes. For example, after the five-step plan above, pass the daily path and the original bars directly.

```python
svg = tasks.render_plot(job.results["study"].daily, kind="performance", format="svg")
html = tasks.render_html(job, charts=[
    {"step": "prices", "table": "frame", "kind": "relative",
     "instruments": ["US:STOCK:BAC", "US:STOCK:JPM", "US:ETF:SPY"]},
    {"step": "study", "table": "daily", "kind": "performance", "title": "After costs"},
    {"step": "study", "table": "daily", "x": "session_date", "y": "turnover"},
])
```

| `kind` | Full input and interpretation |
|---|---|
| `candles` | One instrument with final OHLC bars and measured volume. Pass the result of `research.technical_indicators` for SMA and EMA overlays. Compute on the full history before slicing the display window. Warm-up nulls stay missing. |
| `relative` | Aligned closes indexed to 100 at the first observation. |
| `performance` | Full `daily` from `validate_factor` or `walk_forward`. Plots equity minus one, benchmark equity minus one and drawdown from the running peak including initial capital. |
| `macro` | A single `research.macro_snapshot` with one row per series and date. Separate scales preserve native units. Missing rows are not inferred. Explicit nulls break lines. The axis shows observation dates, which can precede publication. |
| `factor` | `validate_factor(...).labels` for one `sample` (`in_sample` or `out_of_sample`). Requires at least five names per day. Scores tied at their average rank stay together. Q1 through Q5 show average forward returns, equal-weighted within each day then across represented days. Counts exclude empty groups. Daily Spearman IC omits constant cross-sections. Overlapping forward labels are diagnostics only. |
| `correlation` | Pearson correlations of one-bar simple returns with variation in every instrument. |
| `returns` | Trailing 1, 5, 20 and 60 bar returns ending at the final close. Requires 61 or more aligned closes. |

Use `instruments=[...]` to select bars. Asset comparisons require at least two instruments, aligned final bar ends, a common price basis and a single currency when provided. UTC timestamps retain elapsed time. No currency conversions, resampling or forward fills are performed.

Standalone `format` accepts `"png"` (default) or `"svg"`. HTML embeds financial charts as PNG and retains ordinary SVG charts in request order. The report starts one isolated process per render batch to keep PyOmnix logging and global hooks out of the caller. Allow subprocess execution and install a font covering your titles (e.g. Microsoft YaHei or Noto Sans CJK SC for Chinese). Missing plotting dependencies and invalid requests raise errors. A chart request cannot select an output path.

### Comparing factor rules across time

```python
from omnifinan import catalog, data, research

sectors = {
    "US:STOCK:AAPL": "Tech", "US:STOCK:MSFT": "Tech",
    "US:STOCK:BAC": "Banks", "US:STOCK:JPM": "Banks",
}
reference = "US:ETF:SPY"
history = data.bars(
    [*sectors, reference], source="yahoo", price_basis="dividend_adjusted",
    start="2024-01-01", end="2025-01-01",
).require_complete()
stocks = history.frame.loc[history.frame.instrument_id.isin(sectors)]
market = history.frame.loc[history.frame.instrument_id == reference]
weights = {"ret_5": 2, "volatility_20": -1}
scores = research.composite_factor(stocks, weights, sectors=sectors)
rules = {
    "five": {"score_col": "ret_5"},
    "wide": {"score_col": "ret_5", "quantile": 0.5},
    "mix": {"score_col": "composite_score"},
}
settings = dict(train_sessions=63, test_sessions=21, execution_lag=2, cost_rate=0.001)
study = research.walk_forward(scores, rules, **settings)
print(study.summary)
print(study.trials.loc[study.trials.selected, [
    "fold", "candidate", "train_end", "test_start", "test_end", "test_rank", "test_vs_median"
]])
groups = research.regime_performance(study, market, window=20, vol_threshold=0.15)
print(groups.summary)
signals = research.signal_study(stocks, signal="breakout", window=20, periods=5)
print(signals.summary)
evidence = catalog.summarize(
    study, limit=5, inputs={"history": history},
    parameters={"sectors": sectors, "exclude": reference, "weights": weights,
                "candidates": rules, **settings},
)
```

**Score construction.** `composite_factor` uses the same complete members for all components each day. The example gives two thirds of the weight to standardized five-session return and minus one third to standardized 20-session volatility. Standard deviations use a sample denominator. With fixed sector labels, sectors with fewer than two complete observations are excluded before standardization. The final score subtracts each sector's mean. Inspect `composite_count`, `composite_missing` and `composite_reason`. A zero-mean score within a sector does not guarantee neutral positions after ranking.

**Rule comparison.** Predeclare candidate scores, tail fractions, costs and window lengths. A rule uses `score_col` and optionally `quantile` (0.2), `min_universe` (2) and `long_short` (False). With four stocks, the first rule holds one name and the second holds two. Different fractions can give identical trades after rounding. Count the rules tried, including those discarded in earlier runs.

**Execution.** `walk_forward` starts training on the first common executable close. It ranks compounded training returns after costs. Equal returns share a rank and ties for selection go to the first name alphabetically. At the default lag, a training block ending Monday can first use Monday's signal to trade Tuesday's close and earn the return ending Wednesday. Each block starts in cash, pays to enter and exits at its last close with costs. Its first close has zero gross and benchmark return. A 21-close block has at most 20 invested close-to-close returns. Every rule must have an executable target in each block. A missing signal leaves existing weights unchanged within that block. The cost-free equal-weight benchmark uses the same return intervals. Only complete test blocks count. `unused_sessions` reports the trailing remainder.

**Interpretation.** `trials` contains all candidates, including training losers. `daily` and `targets` follow the training winner unless you request a named path. The final exit appears in turnover. `summary` compares fixed choices with the repeated training winner. Inspect the change in mean daily net return, worst fold, test rank and how often the training winner fell below the test median. These are sensitivity diagnostics. They cannot estimate the probability of overfitting. Training windows can overlap and include past test outcomes. Reserve another time interval if the comparisons influence the rule. Use `validate_factor` for a single rule held continuously across one split.

#### A date-bounded holdout and a fixed rule

Choose the rule and dates before observing test performance. Here the earlier four-stock example supplies the input shape. If you have already used those dates for exploration, reserve new dates for an independent test.

```python
from math import isclose

fixed = research.walk_forward(
    scores, rules, holdout=("2024-10-01", "2025-01-01"),
    path_candidate="mix", execution_lag=2, cost_rate=0.001,
)
trial = fixed.trials.set_index("candidate").loc["mix"]
assert fixed.daily.candidate.eq("mix").all()
assert fixed.targets.candidate.eq("mix").all()
assert trial.test_start == fixed.daily.index[0]
assert trial.test_end == fixed.daily.index[-1]
assert isclose(fixed.daily.equity.iloc[-1] - 1, trial.test_return, abs_tol=1e-12)
print(trial.test_start, trial.test_end, trial.test_return)
print(fixed.trials.loc[fixed.trials.selected, ["candidate", "train_return"]])
```

Use `holdout` **instead of** the two session counts. For a JSON plan, keep the same inputs and candidates, remove both counts and add `"holdout": ["2024-10-01", "2025-01-01"], "path_candidate": "mix"` to `params`. The single test covers supplied session dates in `[start, end)`. The model trains from the first common executable close through the signal close for the first holdout trade. Entry and exit count toward the minimum two closes per block. Include bars through the calendar day before the exclusive end, or include a later session if that day was a holiday. Later closes contribute only to `unused_sessions`. Check the actual first and last test dates against the intended calendar.

`path_candidate` also works across rolling blocks. It changes the path returned in `daily` and `targets`, including what `regime_performance` reads. `trials.selected` and the `train_winner` row still describe the training winner. For a fixed path, compare final equity against the corresponding `fixed` summary row. The last close pays exit costs without a new target. Compounded cost drag requires comparing paths with and without fees.

**Market conditions.** `regime_performance` accepts either validation result. Use one reference with the same session dates and exact UTC closes. The example calls a day high-volatility if the preceding 20 returns had annualized sample volatility of at least 15%. Choose the threshold before inspecting performance. Trend uses the same prior closes. `state_at` is the latest input close, `bar_end` the outcome close. Warm-up rows remain visible. `net_vs_sample` compares arithmetic mean daily net returns with all classified days in that sample. The reference determines the group. Strategy excess still uses the original equal-weight benchmark.

**Technical events.** `signal_study` supports `breakout`, `breakdown`, `support_touch` and `resistance_touch`. A touch requires the prior level inside the current low-to-high range. For a custom rule use `signal_col` alone and keep unknown states null. Entry is the next bar's open, exit is the specified subsequent close. Returns always measure the long side before costs. Compare complete events with all complete, known states at that same horizon, including true signals. Review `events.status`, `overlaps` and `selected_nonoverlap`. The last flag retains the first available nonoverlapping events in order. Counts alone cannot establish independent evidence.

### Cross-market lead and lag

```python
import pandas as pd
from omnifinan import data, research

dates = dict(start="2024-10-24", end="2024-12-02")
spy = data.bars(
    "US:ETF:SPY", source="yahoo", price_basis="dividend_adjusted", **dates,
).require_complete()
btc = data.bars(
    "BINANCE:SPOT:BTC/USDT", source="binance", interval="1h", **dates,
).require_complete()
fields = ["instrument_id", "source", "interval", "price_basis", "currency",
          "bar_start", "bar_end", "close", "is_final"]
moves = research.lead_lag(
    pd.concat([spy.frame[fields], btc.frame[fields]], ignore_index=True),
    reference="US:ETF:SPY", alignment="us_close", lags=[-1, 0, 1],
)
print(moves[["lag", "lag_unit", "correlation", "n_pairs", "missing_pairs", "status"]])
```

`lead_lag` reports Pearson correlation of reference return at t with the other return at t + lag. Positive lag puts the reference earlier. The default `same_market` uses the US trading calendar or a uniform Binance grid. Explicit `us_close` samples hourly crypto trades at exact US closes, including early closes. Friday to Monday is one interval. USD and USDT remain separate quote currencies. Missing anchor prices invalidate adjacent returns. Shifts use the uncompressed time axis. Inspect actual endpoints, the sample size at each lag and any `incomplete`, `constant` or `insufficient` status. Correlations describe the whole window through `axis_end`. Do not use the selected lag as contemporaneous evidence.

## Factor Mining and Backtest Interfaces

Quantitative factor pipeline for cross-sectional alpha research.

### Factor Mining (`analysis/factor_mining.py`)

| Function | Purpose |
|----------|---------|
| `add_candidate_factors(df, forward_horizon=5)` | Generate 9 built-in technical factors + forward return label |
| `zscore_by_date(df, factor_cols)` | Cross-sectional z-score normalization per date |
| `daily_ic(frame, factor_col, label_col, method)` | Daily IC time series (pearson or spearman) |
| `evaluate_factors(frame, factor_cols, label_col)` | IC/RankIC summary report for multiple factors |
| `apply_custom_factor(df, name, func, group_col, sort_col, kwargs)` | Apply single custom factor |
| `apply_custom_factors(df, factors)` | Apply multiple custom factors (Sequence[CustomFactorSpec] or dict) |

Input contract: DataFrame with `[date, symbol, close, high, low, volume]` columns.

Output of `evaluate_factors`:
- `factor`, `ic_mean`, `ic_std`, `ic_ir`, `rank_ic_mean`, `rank_ic_std`, `rank_ic_ir`, `obs_days`
- Sorted by `rank_ic_mean` descending.

Spearman correlations use average ranks for tied observations and do not require SciPy.

### Factor Backtest (`analysis/factor_backtest.py`)

| Function | Purpose |
|----------|---------|
| `build_cross_sectional_weights(frame, score_col, quantile, long_short)` | Daily target weights from factor ranks |
| `run_daily_backtest(frame, weights, cost_rate)` | Daily backtest with configurable execution_lag and turnover costs |
| `perf_stats(ret, equity)` | Standard performance statistics |

Output of `run_daily_backtest`: DataFrame with `gross_ret`, `cost`, `net_ret`, `turnover`, `equity`, `drawdown`, `bench_ret`, `bench_equity`.

Output of `perf_stats`: `total_return`, `annual_return`, `annual_vol`, `sharpe`, `max_drawdown`, `win_rate`.

### Qlib-Style Factor DSL (`research/factors.py`)

Primitives: `ref(s, n)`, `mean(s, n)`, `std(s, n)`, `rank(s, n)`.

Use `apply_factor("Ref($close,1)", df)` for a supported expression. It computes each factor in input order within each `instrument_id`. Supply a single series if the ID column is absent. If present, `bar_end` must strictly increase per instrument. A negative shift in `ref` reads future observations.

Custom factors can return a Series with matching row labels. Arrays, lists, tuples and unnamed default RangeIndex outputs are positional. Preserve observation times when reshaping. Before validating a rule, verify when each external score was known. Label-name checks cannot establish this.

For `valuation_signal`, provide finite positive market price, intrinsic value and margin threshold. A nonpositive valuation cannot define the relative margin used by this function.

## Retained legacy integrations

Install `.[legacy]` for the retained integrations. Older regional providers, visualizations and offline option math remain separate. Option feeds are deferred. The old AI graph, REST app and portfolio backtester are in the source repository archive and are inactive.

| Import path | Implementation |
| --- | --- |
| `omnifinan.unified_api` | Re-exports and forwarding functions for the modules in `omnifinan.legacy`. |
| `omnifinan.data.unified_service.UnifiedDataService` | Service class assembled from market, company, macro, record, option and GEX components in `omnifinan.data.services`. |
| `omnifinan.data.providers.factory.create_data_provider` | Legacy provider factory. |
| `omnifinan.data.cache.DataCache` | Previous cache and dataset access. |
| `omnifinan.data_models.MarketType` | Legacy market enumeration. |

New code can use the public query and research functions without importing these modules.

## Provider Registry

| Provider | Name strings | Markets | Capabilities |
|----------|-------------|---------|-------------|
| AkShare | `"akshare"` | CN, US, HK | Prices, financials, A-share raw news, macro (CN+intl) |
| YFinance | `"yfinance"`, `"yf"`, `"yahoo"` | US, global, crypto | Prices, financials, news |
| SEC EDGAR | `"sec_edgar"`, `"sec"` | US | Financial metrics, line items from XBRL |

Provider factory:
- `create_data_provider("akshare")`

## DataProvider Contract

All providers implement:
- `get_prices(ticker, start_date, end_date, interval) -> list[Price]`
- `get_financial_metrics(ticker, end_date, period, limit) -> list[FinancialMetrics]`
- `search_line_items(ticker, period, limit) -> list[LineItem]`
- `get_company_news_raw(ticker, start_date, end_date, limit) -> list[CompanyNews]`
  - Provider-level contract only. This is raw article discovery, not integrated event output.
- `get_insider_trades(ticker, end_date, start_date, limit) -> list[InsiderTrade]`
- `get_market_cap(ticker, end_date) -> float | None`
- `get_macro_indicators(start_date, end_date) -> dict`

## UnifiedDataService API Path

Existing integrations can still use these `UnifiedDataService` methods.
- `get_prices`
- `get_financial_metrics`
- `get_line_items`
- `get_company_news`
- `get_insider_trades`
- `get_macro_indicators`
- `get_macro_indicators_structured`
- `get_stock_option_chain`
- `get_futures_option_chain`
- `get_stock_option_chain_analytics`
- `get_futures_option_chain_analytics`

## Option Analytics Contract

Use first when tasks request IV/skew/term-structure/Greeks:
- `UnifiedDataService.get_stock_option_chain_analytics(...)`
- `UnifiedDataService.get_futures_option_chain_analytics(...)`
- `UnifiedDataService.get_stock_option_gex(...)`

Market compatibility:
- China A-share / HK equity tickers currently have no options support in provider stack.
- In that case, stock-option APIs return explicit unavailability:
  - `meta.source = "fixed_sources_unavailable"`
  - `meta.error` with clear reason
- Do not treat this as a fatal workflow error.
- Futures option chains are also explicit unavailable in the current moomoo-only provider stack.
- Crypto pair symbols are normalized to base asset for options endpoints:
  - `BTC-USDT`, `BTC-USD`, `BTCUSDT` -> `BTC`
  - `ETH-USDT`, `ETH-USD`, `ETHUSDT` -> `ETH`

Return contract:
- `meta` (inherits chain metadata + `analytics_version`)
- `data` (raw option rows)
- `raw` (provider raw payload)
- `analytics.summary` (`option_count`, `enriched_count`, `underlying_price`, `median_iv`)
- `analytics.surface` (per-contract normalized metrics with IV/Greeks)
- `analytics.term_structure` (ATM IV by expiry)
- `analytics.skew_by_expiry` (`risk_reversal_25d`, `butterfly_25d`, ATM IV)
- `analytics.smile_by_expiry` (IV smile points by strike/moneyness per expiry)
- `analytics.max_pain` (overall and per-expiry max pain strike)
- `analytics.levels` (primary support/resistance from put/call OI walls)
- `analytics.implied_vs_realized` (`current_atm_iv`, `historical_volatility`, `iv_minus_hv`, `iv_to_hv_ratio`)
- `analytics.summary.iv_historical_percentile` (requires `iv_history` input)
- `analytics.errors` (explicit calculation issues)

IV normalization rule:
- Provider `iv` fields may arrive as percentage points (for example `87.4` meaning `87.4%`).
- Analytics normalizes chain-level provider IV inputs to Black-Scholes decimal volatility before Greeks/GEX calculation.
- `analytics.surface[*].iv`, `median_iv`, ATM IV, skew, smile, and GEX all use normalized decimal IV.

`get_stock_option_gex(...)` notes:
- `expiration=YYYY-MM-DD` restricts provider fetch to one expiry when supported.
- `gex_expiration` overrides `expiration` for GEX-only calls.
- `exp_date` supports post-fetch expiry bucket filters:
  - `all`
  - `0dte`
  - `7dte` / `14dte` / any `Ndte` token (resolved to nearest available DTE bucket)
  - `monthly` (nearest third-Friday monthly expiry)
  - `quarterly` (nearest third-Friday in Mar/Jun/Sep/Dec)
  - tokens can be combined with `+`, e.g. `7dte+monthly`
- `gex_data.metadata.gamma_flip_price` is only populated when net GEX crosses zero inside the internal spot sweep band (`0.7x` to `1.3x` current spot). Otherwise it remains `null`.

## Legacy company news

`get_company_news(ticker, start_date=None, end_date=None, limit=10)` integrates locally stored records with current discovery. A-shares use AkShare. US and Hong Kong updates use Yahoo headline metadata. Paid search connectors are retired. Existing datasets remain on disk, including older source labels. The legacy filter includes the end date and the current feed cannot backfill an arbitrary historical window.

`IntegratedNewsEvent` keeps event IDs, primary publisher and link, other source links, tags and deterministic publisher scores. Use the timezone-aware timestamps from the new data interfaces for event studies. The older clustering and scoring fields are descriptive heuristics.
