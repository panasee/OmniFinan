"""Lightweight factor DSL helpers inspired by qlib."""

from __future__ import annotations

import pandas as pd


def ref(series: pd.Series, n: int) -> pd.Series:
    """Shift a series by n observations. A negative n reads future observations."""
    return series.shift(n)


def mean(series: pd.Series, n: int) -> pd.Series:
    """Compute the arithmetic mean over each complete window of n observations."""
    return series.rolling(window=n, min_periods=n).mean()


def std(series: pd.Series, n: int) -> pd.Series:
    """Compute the sample standard deviation over each complete window of n observations."""
    return series.rolling(window=n, min_periods=n).std()


def rank(series: pd.Series, n: int) -> pd.Series:
    """Rank the last value within each complete window of n observations, averaging ties."""
    return series.rolling(window=n, min_periods=n).apply(lambda x: pd.Series(x).rank().iloc[-1])


def apply_factor(name: str, df: pd.DataFrame, column: str = "close") -> pd.Series:
    """Compute a built-in factor in input order, separately per instrument_id.

    If bar_end is present, closes must be strictly increasing within each
    instrument. Without instrument_id the frame represents a single series.
    """
    formulas = {
        "Ref($close,1)": (ref, 1),
        "Mean($close,5)": (mean, 5),
        "Std($close,20)": (std, 20),
        "Rank($close,20)": (rank, 20),
    }
    if name not in formulas:
        raise ValueError(f"Unsupported factor expression: {name}")
    fn, window = formulas[name]
    ids = df.get("instrument_id")
    if ids is not None and (ids.isna().any() or ids.eq("").any()):
        raise ValueError("Expected nonempty instrument_id values")
    if "bar_end" in df:
        times = pd.to_datetime(df["bar_end"], format="ISO8601", utc=True)
        previous = times.shift() if ids is None else times.groupby(ids, observed=True).shift()
        if times.isna().any() or times.le(previous).any():
            raise ValueError("Expected strictly increasing bar_end per instrument")
    if ids is None or df.empty:
        return fn(df[column], window)
    return df[column].groupby(ids, sort=False, observed=True).transform(fn, window)
