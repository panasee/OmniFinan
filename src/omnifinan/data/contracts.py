"""Small typed boundary between the public queries and individual data feeds."""

from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from typing import Any

import pandas as pd


class DataError(RuntimeError):
    """A requested data source failed or returned unusable data."""

    code = "source_error"
    hint = "Check the named source, identifier and response before using the result."

    def __init__(self, message: str = "", *, source=None, dataset=None, subject=None, issues=None):
        super().__init__(message)
        self.source = source
        self.dataset = dataset
        self.subject = subject
        self.issues = issues

    def as_dict(self) -> dict:
        """Expose the query context and corrective action without exception internals."""
        info = {"code": self.code, "reason": str(self), "hint": self.hint}
        for key in ("source", "dataset", "subject", "issues"):
            value = getattr(self, key)
            if value is not None:
                info[key] = value
        return info


class MissingConfiguration(DataError):
    code = "missing_config"
    hint = "Configure the named environment variable before querying this source."


class UnsupportedQuery(DataError):
    """This source cannot answer the requested question at the given precision."""

    code = "unsupported"
    hint = "Check data.capabilities() and the requested product, interval and as_of support."


class IncompleteData(DataError):
    code = "incomplete"
    hint = "Inspect coverage and issues before drawing conclusions from partial data."


class CacheError(DataError):
    code = "cache_error"
    hint = "Check the cache location, permissions and stored data before querying again."


class CacheMiss(CacheError):
    code = "cache_miss"
    hint = "Inspect data.plan_bars() for gaps. Populate the same cache online if permitted."


@dataclass(frozen=True)
class Query:
    """One resolved subject, a half-open UTC window and an optional information cutoff."""

    subject: str
    start: datetime
    end: datetime
    as_of: datetime | None = None
    as_of_date: date | None = None
    interval: str = "1d"
    price_basis: str = "trade"
    session: str = "24x7"
    versions: str = "latest_visible"
    options: dict[str, Any] = field(default_factory=dict)
    now: datetime = field(default_factory=lambda: datetime.now(UTC))

    @property
    def step(self) -> pd.Timedelta:
        return pd.Timedelta(
            int(self.interval[:-1]), unit={"d": "D", "m": "min", "h": "h"}[self.interval[-1]]
        )


@dataclass
class DataResult:
    """Long form observations with per-subject coverage, provenance and failures."""

    frame: pd.DataFrame
    meta: dict[str, Any]
    coverage: dict[str, dict[str, Any]]
    issues: list[dict[str, Any]]

    def require_complete(self) -> "DataResult":
        if (
            self.issues
            or not self.coverage
            or any(not row["complete"] for row in self.coverage.values())
        ):
            raise IncompleteData(
                f"Unverified query result: {self.issues or self.coverage}",
                source=self.meta.get("source"),
                dataset=self.meta.get("dataset"),
                issues=self.issues,
            )
        return self
