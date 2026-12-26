"""Public data queries and typed failure states."""

from .contracts import (
    CacheError,
    CacheMiss,
    DataError,
    DataResult,
    IncompleteData,
    MissingConfiguration,
    UnsupportedQuery,
)
from .health import source_health
from .queries import (
    actions,
    bars,
    capabilities,
    facts,
    filings,
    funding,
    headlines,
    ibkr_minutes,
    macro,
    open_interest,
    plan_bars,
    resolve,
)

__all__ = [
    "actions",
    "bars",
    "capabilities",
    "facts",
    "filings",
    "funding",
    "headlines",
    "ibkr_minutes",
    "macro",
    "open_interest",
    "plan_bars",
    "resolve",
    "source_health",
    "CacheError",
    "CacheMiss",
    "DataError",
    "DataResult",
    "IncompleteData",
    "MissingConfiguration",
    "UnsupportedQuery",
]
