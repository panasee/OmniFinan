# OmniFinan

Python 3.12+ financial data and reproducible research tools for external agents and notebooks. No model, broker account, order entry or AI framework is required. Version 1.0.0 introduces a new public API.

OmniFinan 1.0.0 includes [date-bounded factor tests and fixed-rule paths](https://github.com/panasee/OmniFinan/blob/1.0.0/src/omnifinan/docs/interface-reference.md#a-date-bounded-holdout-and-a-fixed-rule), [liquidity lags without Treasury yields](https://github.com/panasee/OmniFinan/blob/1.0.0/src/omnifinan/docs/interface-reference.md#liquidity-and-crypto) and an [external financial statement example](https://github.com/panasee/OmniFinan/blob/1.0.0/src/omnifinan/docs/interface-reference.md#external-sec-facts). See the [release audit](https://github.com/panasee/OmniFinan/blob/1.0.0/docs/research-acceptance.md#100).

## Quick start

Install with `python -m pip install omnifinan==1.0.0`. For development, use `python -m pip install -e .` from the checkout. Query free public data directly from Python.

```python
from omnifinan import data, research

universe = ["US:STOCK:AAPL", "US:STOCK:MSFT", "US:ETF:SPY"]
history = data.bars(
    universe, source="yahoo", start="2024-04-01", end="2024-06-01",
    price_basis="dividend_adjusted",
).require_complete()

print(history.coverage)
print(research.relative_strength(history.frame, benchmark="US:ETF:SPY", periods=20))
```

The comparison uses the last 21 aligned closes. It describes a supplied list using the currently published price history. It does not reconstruct past index membership or historical information sets.

```python
btc = data.bars(
    ["BINANCE:SPOT:BTC/USDT", "BINANCE:PERP:BTC/USDT:USDT"],
    source="binance", start="2024-05-02", end="2024-05-03",
)
print(btc.frame[["instrument_id", "close", "volume", "currency"]])

latest = data.macro("FRED:UNRATE", start="2024-01-01", end="2024-04-01", source="fred_csv")
print(latest.frame[["observation_date", "value"]])
```

## Run a research plan

Use the [Codex skill](https://github.com/panasee/OmniFinan/blob/1.0.0/src/omnifinan/docs/SKILL.md) for agent workflows. To install it, copy the three Markdown files under `src/omnifinan/docs/` together into the `omnifinan` folder under your Codex skills directory. Keep the Python package available in the selected environment.

```python
from omnifinan import tasks

plan = {"version": 1, "steps": [
    {"id": "prices", "call": "data.bars",
     "params": {"instruments": ["US:STOCK:AAPL", "US:ETF:SPY"], "source": "yahoo",
                "price_basis": "dividend_adjusted", "start": "2024-04-01", "end": "2024-06-01"}},
    {"id": "rank", "call": "research.relative_strength",
     "inputs": {"bars": {"step": "prices"}}, "params": {"benchmark": "US:ETF:SPY", "periods": 20}},
]}
print(tasks.validate(plan))
job = tasks.run(plan, limit=2)
print(job.results["rank"])
print(job.report["steps"]["rank"]["quality"])
```

Inspect `tasks.schema("data.bars")` or run `python -m omnifinan.tasks schema` for the JSON contract. The [five-step example](https://github.com/panasee/OmniFinan/blob/1.0.0/src/omnifinan/docs/interface-reference.md#research-plans) shows data reuse, offline replay, evidence and printable HTML with SVG charts. Run only plans whose requests you intend to make. Offline validation checks structure and references. It cannot verify provider coverage.

## Plan a batch and replay it offline

`data.source_health()` checks local configuration without making requests. To test one live feed, use `data.source_health("yahoo", "bars", live=True)`. A successful probe only verifies its own sample. The plan below checks the requested calendar and cache without writing files or contacting the provider.

```python
import json
from tempfile import TemporaryDirectory
from omnifinan import catalog, data, research

names = ["US:STOCK:AAPL", "US:STOCK:MSFT", "US:ETF:SPY"]
rule = {"benchmark": names[-1], "periods": 20}
with TemporaryDirectory() as root:
    request = dict(
        instruments=names, source="yahoo", start="2024-04-01", end="2024-06-01",
        price_basis="dividend_adjusted", cache=root,
    )
    plan = data.plan_bars(**request, min_bars=rule["periods"] + 1)
    if not plan["can_query"]:
        raise ValueError(plan["issues"])
    print(plan["network_subjects"])
    history = data.bars(**request, workers=3).require_complete()
    replay = data.bars(**request, cache_only=True).require_complete()
    ranking = research.relative_strength(replay.frame, **rule)
    evidence = catalog.summarize(ranking, inputs={"bars": replay}, parameters=rule)
    print(json.dumps(evidence, allow_nan=False))
```

The demo discards its temporary cache on exit. Use an existing cache directory or `cache=True` with `OMNIX_PATH` for later reuse. Each query defaults to one worker. Results preserve input order even with concurrent requests. A cache miss in read-only mode raises `data.CacheMiss`. For expected provider failures, catch `data.DataError` and inspect `exc.as_dict()`. See [batch execution and evidence](https://github.com/panasee/OmniFinan/blob/1.0.0/src/omnifinan/docs/interface-reference.md#batch-execution-and-evidence) for limitations.

## Screen a fixed universe and validate one rule

The following study uses four stocks and a separate benchmark. Each sector contains only the two names shown. The short window demonstrates the API and cannot establish predictive power.

```python
from omnifinan import data, research

members = {
    "US:STOCK:AAPL": "Technology", "US:STOCK:MSFT": "Technology",
    "US:STOCK:JPM": "Banks", "US:STOCK:BAC": "Banks",
}
benchmark = "US:ETF:SPY"
bars = data.bars(
    [*members, benchmark], source="yahoo", start="2024-04-01", end="2024-06-01",
    price_basis="split_adjusted",
).require_complete().frame

screen = research.screen_market(bars, members, benchmark, periods=20, min_excess=0)
print(screen[["instrument_id", "rank", "selected", "reason"]])
rotation = research.sector_rotation(bars, members, benchmark, periods=20)
print(rotation.loc[rotation.bar_end == rotation.bar_end.max()])
participation = research.sector_breadth(bars, members, benchmark, periods=20)
print(participation.tail(2)[["sector", "rank", "outperform_fraction", "new_high_count"]])
levels = research.price_structure(bars, windows=[5, 20])
print(levels.loc[levels.bar_end == levels.bar_end.max()])

study = research.validate_factor(
    bars.loc[bars.instrument_id.isin(members)],
    score_col="ret_5", split_date="2024-05-01", execution_lag=2, cost_rate=0.001,
)
print(study.summary[["total_return", "benchmark_return", "cost_sum", "rank_ic", "ic_days"]])
```

SPY is the screen benchmark. The backtest uses the equal-weight return of the four supplied stocks. A score known at the close trades at the next close by default. Holdings carry across the split and diagnostics exclude forward labels that cross it. Keep the input universe fixed independently of the final screen to avoid selecting historical winners with future information.

### Inspect a signal from an external agent

Continue with the same `bars` and `members` from the preceding example. This illustrates a separate, fixed RSI rule on the same dates. Reusing a split to choose a rule does not provide an independent test.

```python
import json
from omnifinan import catalog, research

print(catalog.describe("research.technical_indicators")["parameters"])
features = research.technical_indicators(
    bars.loc[bars.instrument_id.isin(members)], window=10, period=5,
)
print(catalog.summarize(features, limit=0)["tables"]["frame"]["diagnostics"])
check = research.validate_factor(
    features, score_col="rsi", split_date="2024-05-01", execution_lag=2, cost_rate=0.001,
)
print(json.dumps(catalog.summarize(check, limit=2)["tables"]["summary"], allow_nan=False))
```

Use `catalog.describe()` for all public query and research functions. A preview limit applies to each table separately. Counts cover the full result. Check `warmup` and `undefined` before using an indicator. Do not fill absent scores with zero. For mark and index prices set `include_obv=False` because their volume is unobserved.

## Compare macro observations

```python
from omnifinan import data, research

rates = data.macro(
    ["FRED:DGS10", "FRED:DGS2"], source="fred_csv", start="2024-05-06", end="2024-05-11",
).require_complete()
print(research.rate_spread(rates.frame, "FRED:DGS10", "FRED:DGS2", unit="Percent"))

jobs = data.macro(
    "FRED:UNRATE", source="fred_csv", start="2023-01-01", end="2024-06-01",
).require_complete()
changes = research.macro_changes(jobs.frame, frequency="Monthly", unit="Percent")
print(changes[["observation_date", "value", "mom_diff", "yoy_diff"]].tail())
```

These CSV examples use current observations. For historical work see the [versioned macro and company research examples](https://github.com/panasee/OmniFinan/blob/1.0.0/src/omnifinan/docs/interface-reference.md#research-workflows).

## Monitor markets and study announcements

```python
from datetime import timedelta
from omnifinan import data, research

releases = data.headlines("FED:MONETARY", source="fed", limit=5).require_complete().frame
bars = data.bars(
    ["US:ETF:QQQ", "US:ETF:SPY"], source="yahoo",
    start=releases.published_at.min().date() - timedelta(days=45),
    end=releases.published_at.max().date() + timedelta(days=7),
).require_complete().frame

monitor = research.market_monitor(
    bars, thresholds={"ret_1": ("<=", -0.02), "relative_volume": (">=", 1.5)}
)
print(monitor.internals.tail())
print(monitor.hits.tail())

study = research.event_study(
    bars, releases, time_col="published_at", benchmark="US:ETF:SPY", periods=2,
)
print(study[["event_at", "entry_at", "exit_at", "excess_return", "status", "overlaps"]])
```

The study measures QQQ against SPY from the first eligible regular open through the second close. It can miss an immediate reaction before that open. Check for overlapping windows and incomplete events before aggregating. The latest feed is a snapshot and cannot establish what an archive would have contained.

See the [US liquidity and Binance examples](https://github.com/panasee/OmniFinan/blob/1.0.0/src/omnifinan/docs/interface-reference.md#liquidity-and-crypto) for cross-asset analysis.

## Research by question

| Question | Call and interpretation |
| --- | --- |
| How widespread was sector leadership? | [`sector_breadth`](https://github.com/panasee/OmniFinan/blob/1.0.0/src/omnifinan/docs/interface-reference.md#screening-rotation-and-validation) measures participation within fixed groups. |
| Did earnings growth translate into cash? | [`earnings_trends`](https://github.com/panasee/OmniFinan/blob/1.0.0/src/omnifinan/docs/interface-reference.md#company-flows-and-valuation) compares single quarters and retains trailing valuation multiples. |
| How did growth and inflation change? | [`us_cycle`](https://github.com/panasee/OmniFinan/blob/1.0.0/src/omnifinan/docs/interface-reference.md#us-cycle-and-weekly-market-comparisons) compares changes in annual growth rates. |
| How did markets move around rate and liquidity changes? | [`us_transmission`](https://github.com/panasee/OmniFinan/blob/1.0.0/src/omnifinan/docs/interface-reference.md#us-cycle-and-weekly-market-comparisons) pairs changes with same-week or later weekly returns. |
| How active were perpetuals relative to spot? | [`perp_crowding`](https://github.com/panasee/OmniFinan/blob/1.0.0/src/omnifinan/docs/interface-reference.md#liquidity-and-crypto) aligns turnover, basis, funding and open interest by contract. |
| Did the close break a prior range on higher volume? | [`price_structure`](https://github.com/panasee/OmniFinan/blob/1.0.0/src/omnifinan/docs/interface-reference.md#batch-technical-indicators) checks multiple lookbacks without including the current bar in the baseline. |

[Compare multiple rules](https://github.com/panasee/OmniFinan/blob/1.0.0/src/omnifinan/docs/interface-reference.md#comparing-factor-rules-across-time) with `composite_factor`, `walk_forward` and `regime_performance`. Use `signal_study` to measure technical events against a next-open baseline. For a US stock or ETF and crypto, [`lead_lag`](https://github.com/panasee/OmniFinan/blob/1.0.0/src/omnifinan/docs/interface-reference.md#cross-market-lead-and-lag) can sample both markets at exact US closing times.

## Choose the information set

| Operation | Inputs and limits |
|---|---|
| `data.capabilities()`, `data.resolve(...)` | Inspect supported combinations or normalize qualified identifiers offline. Neither verifies the listing or connectivity. |
| `data.headlines()` | Latest US stock or ETF headlines from Yahoo, or [Federal Reserve releases](https://www.federalreserve.gov/feeds/feeds.htm). No historical queries or article bodies. |
| `data.bars()`, `data.actions()` | Yahoo US stocks and ETFs. Regular daily sessions, split or dividend adjusted. Actions use ex-dates. [yfinance usage notes](https://ranaroussi.github.io/yfinance/) apply. |
| `data.bars(interval="1m", ...)` | Yahoo regular sessions or Alpaca historical SIP with multi-symbol requests and separate pre/regular/post sessions. Binance spot trade bars use UTC. See [minute validation](src/omnifinan/docs/interface-reference.md#minute-ohlcv). |
| `data.trades()` | Historical Alpaca SIP prints for short timestamp windows, with raw condition codes and special trade flags. |
| `data.ibkr_minutes()` | Offline validation of an external IBKR Last snapshot. The caller identifies the US contract. Volume stays in reported units. |
| `data.bars()`, `data.funding()`, `data.open_interest()` | Binance BTC/USDT and ETH/USDT. Distinguish spot from USDT-settled perpetuals. Trade, mark and index bars are separate. OI covers the latest month. |
| `data.filings()`, `data.facts()` | SEC submissions and company facts. Set `SEC_USER_AGENT` to a descriptive identity including contact details. Use CIK for historical issuer identity. |
| `data.macro()` | FRED/ALFRED requires `FRED_API_KEY`. Use `source="fred_csv"` explicitly for keyless latest values without units or vintage metadata. |

All data windows include start and exclude end. Use calendar dates for US and macro data. Intraday Binance timestamps require a timezone. Bars include only completed sessions. Use `as_of` for a historical cutoff in SEC and FRED. Unsupported sources raise `UnsupportedQuery`. No automatic changes of source or time precision.

Bar caching is opt-in. Set `cache=True` with `OMNIX_PATH` defined, or pass a cache root. Use `refresh=True` to request corrections. The new cache never prunes historical datasets. Logs, credentials and runtime data belong outside this repository.

See the [agent guide](https://github.com/panasee/OmniFinan/blob/1.0.0/src/omnifinan/docs/SKILL.md), [API reference](https://github.com/panasee/OmniFinan/blob/1.0.0/src/omnifinan/docs/interface-reference.md) and [executed example workflow](https://github.com/panasee/OmniFinan/blob/1.0.0/scripts/backtester_demo.ipynb).

## Research acceptance checks

See the [research acceptance checks](https://github.com/panasee/OmniFinan/blob/1.0.0/docs/research-acceptance.md) for tested windows, independent calculations, known gaps and offline regression commands. Read `catalog.describe("research.validate_factor")["notes"]` for the execution clock before interpreting factor results.

## Migration and tests

The core package includes the task runner and public feeds. Install the `pdf` extra only for PDF text extraction. The `dev` extra contains pytest and Ruff. Earlier development installations also requested Black, isort, mypy and pre-commit. Install those separately if your own workflow uses them.

### Optional financial charts

From this checkout install `python -m pip install -e ".[plot]"` for PyOmnix 2.x. The published 1.0.0 wheel predates this extra. Use the complete `history` from Quick start to generate a standalone chart.

```python
from omnifinan import tasks

png = tasks.render_plot(history.frame, kind="relative", title="US stocks and SPY")
```

The [financial chart reference](src/omnifinan/docs/interface-reference.md#financial-charts) covers PNG and SVG bytes, candlesticks, normalized closes, drawdowns, macro panels, factor diagnostics and heatmaps. Plain `x`/`y` charts in HTML still use the built-in SVG renderer with no plotting installation.

Use `data` and `research` for new studies. The [interface reference](https://github.com/panasee/OmniFinan/blob/1.0.0/src/omnifinan/docs/interface-reference.md#retained-legacy-integrations) lists optional import paths for older data services, regional providers, visualization and offline option math. The original agent graph, model client, portfolio workflow and AI backtester are [archived as source](https://github.com/panasee/OmniFinan/blob/1.0.0/archive/f675ccf/README.md). They are excluded from the installed package. Option feeds remain outside the active workflows.

Install `python -m pip install -e ".[legacy,plot,dev]"` for the full suite. Set a temporary `OMNIX_PATH` and run `python -m pytest tests`. To exercise the offline example and missing plotting dependency with just the core package and pytest, run `python -m pytest tests/test_research_workflow.py tests/test_task_plot.py`.
