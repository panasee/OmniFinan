# YFinance Internal Unification Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Unify OmniFinan's internal Yahoo Finance usage behind a single adapter while preserving existing public APIs and response shapes.

**Architecture:** Add one internal Yahoo adapter in the data providers package, then route existing yfinance call sites through it in small, test-backed steps. Keep current business-layer cache and macro policy behavior intact while adding short-lived adapter-level request caching for repeated Yahoo lookups.

**Tech Stack:** Python, yfinance, pandas, pytest, OmniFinan DataCache

---

### Task 1: Add Adapter Tests First

**Files:**
- Create: `tests/test_yahoo_adapter.py`
- Read: `src/omnifinan/data/providers/yfinance_provider.py`
- Read: `src/omnifinan/data/news.py`
- Read: `src/omnifinan/data/providers/sec_edgar_provider.py`

- [ ] **Step 1: Write failing tests for adapter behaviors**
- [ ] **Step 2: Cover symbol resolution, fast-info fallback, and cache reuse**
- [ ] **Step 3: Run the adapter test file and confirm failures reflect missing adapter**

### Task 2: Add Internal Yahoo Adapter

**Files:**
- Create: `src/omnifinan/data/providers/yahoo_adapter.py`
- Modify: `src/omnifinan/data/providers/__init__.py`

- [ ] **Step 1: Implement lazy yfinance import and adapter construction**
- [ ] **Step 2: Add symbol normalization and lightweight resolution helpers**
- [ ] **Step 3: Add cached quote/profile/company-name/asset-kind helpers**
- [ ] **Step 4: Add shared history download normalization helper**
- [ ] **Step 5: Run adapter tests and make them pass**

### Task 3: Route YFinanceProvider Through Adapter

**Files:**
- Modify: `src/omnifinan/data/providers/yfinance_provider.py`
- Test: `tests/test_runtime_config.py`

- [ ] **Step 1: Replace direct yfinance imports with adapter usage**
- [ ] **Step 2: Preserve current fallback behavior for non-US and non-crypto cases**
- [ ] **Step 3: Verify price output shape remains unchanged**

### Task 4: Route SEC/EDGAR and News Metadata Through Adapter

**Files:**
- Modify: `src/omnifinan/data/providers/sec_edgar_provider.py`
- Modify: `src/omnifinan/data/news.py`
- Test: `tests/test_company_news_integration.py`

- [ ] **Step 1: Replace SEC/EDGAR market-cap lookup direct yfinance calls**
- [ ] **Step 2: Replace company-name and asset-kind direct yfinance calls in news module**
- [ ] **Step 3: Run company-news tests to verify behavior is stable**

### Task 5: Route Macro Yahoo Series Through Adapter

**Files:**
- Modify: `src/omnifinan/unified_api.py`
- Test: `tests/test_macro_source_policy.py`

- [ ] **Step 1: Change `_yfinance_fetch_series` to use adapter history helper**
- [ ] **Step 2: Preserve current macro error payload semantics**
- [ ] **Step 3: Run macro policy tests to confirm no fixed-source regressions**

### Task 6: Final Regression Pass

**Files:**
- Test: `tests/test_yahoo_adapter.py`
- Test: `tests/test_company_news_integration.py`
- Test: `tests/test_macro_source_policy.py`
- Test: `tests/test_runtime_config.py`

- [ ] **Step 1: Run targeted regression suite**
- [ ] **Step 2: Inspect any failures and patch minimal fixes**
- [ ] **Step 3: Summarize changed files, remaining risks, and deferred follow-ups**
