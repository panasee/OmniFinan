"""Fixed-universe market screens and group performance on a shared trading calendar."""

from collections.abc import Mapping
from numbers import Real

import numpy as np
import pandas as pd

from .market import _ordered_bars, _price_change


def _market_panel(
    bars: pd.DataFrame, members: Mapping[str, str], benchmark: str, periods: int
) -> pd.DataFrame:
    if not members or benchmark in members:
        raise ValueError("Supply members separately from the benchmark")
    if any(not isinstance(v, str) or not v.strip() for pair in members.items() for v in pair):
        raise ValueError("Member identifiers and sector labels must be nonempty strings")
    names = [benchmark, *members]
    data = _ordered_bars(bars.loc[bars["instrument_id"].isin(names)], periods)
    for key in ("price_basis", "currency", "interval", "source"):
        if data[key].isna().any() or data[key].nunique() != 1:
            raise ValueError(f"Comparison requires one {key}")
    closes = data.pivot(index="bar_end", columns="instrument_id", values="close")
    panel = closes.reindex(columns=names)
    if panel[benchmark].isna().any() or len(panel) <= periods:
        raise ValueError("Benchmark must cover every session and the full lookback")
    opens = data.pivot(index="bar_end", columns="instrument_id", values="bar_start")
    if opens.nunique(axis=1).gt(1).any():
        raise ValueError("Expected identical trading sessions")
    return panel


def screen_market(
    bars: pd.DataFrame,
    members: Mapping[str, str],
    benchmark: str,
    *,
    periods: int = 20,
    min_return: float | None = None,
    min_excess: float | None = None,
) -> pd.DataFrame:
    """Rank the last complete lookback in the supplied window and report every exclusion.

    Supply a verified benchmark and the requested instrument -> sector mapping.
    A missing member or incomplete lookback never receives a score. Thresholds are
    inclusive, in simple fractional returns. Ranks precede threshold filtering.
    """
    for threshold in (min_return, min_excess):
        if threshold is not None and (
            isinstance(threshold, bool)
            or not isinstance(threshold, Real)
            or not np.isfinite(threshold)
        ):
            raise ValueError("Thresholds must be finite numbers")
    panel = _market_panel(bars, members, benchmark, periods)
    periods = int(periods)
    window = panel.tail(periods + 1)
    changes = _price_change(window.iloc[-1], window.iloc[0])
    valid = window.notna().all()
    result = pd.DataFrame({"sector": pd.Series(members)})
    result.index.name = "instrument_id"
    result["bar_end"] = window.index[-1]
    result["bars_observed"] = window.count()
    result[f"ret_{periods}"] = changes.where(valid)
    result["benchmark_return"] = changes[benchmark]
    excess = result[f"ret_{periods}"] - changes[benchmark]
    result["excess_return"] = excess
    result["rank"] = excess.rank(ascending=False, method="min").astype("Int64")
    result["reason"] = ""
    if min_return is not None:
        result.loc[result[f"ret_{periods}"] < min_return, "reason"] = "below_return"
    if min_excess is not None:
        result.loc[excess < min_excess, "reason"] = "below_excess"
    result.loc[result["bars_observed"] <= periods, "reason"] = "incomplete_window"
    result.loc[~result.index.isin(panel.dropna(axis=1, how="all").columns), "reason"] = "no_data"
    result["selected"] = result["reason"].eq("")
    return result.reset_index().sort_values(["rank", "instrument_id"], ignore_index=True)


def sector_rotation(
    bars: pd.DataFrame, members: Mapping[str, str], benchmark: str, *, periods: int = 20
) -> pd.DataFrame:
    """Rank mean member returns per sector and session on a complete fixed universe.

    Equal weights apply at the start of each rolling window. A positive rank_change
    is an improvement from the preceding session. Ties share the minimum rank.
    """
    return _sector_metrics(bars, members, benchmark, periods, details=False)


def sector_breadth(
    bars: pd.DataFrame, members: Mapping[str, str], benchmark: str, *, periods: int = 20
) -> pd.DataFrame:
    """Add member participation, dispersion and closing extremes to sector rotation.

    Use a fixed instrument-to-sector mapping and a separate benchmark. For the
    entire supplied universe, give every member the same label. Each row needs
    N+1 aligned closes. Median and population dispersion use N-bar fractional
    returns. Outperformance is strict. Compare each current close with the mean,
    maximum and minimum of its previous N closes, excluding the current bar.
    Equal highs and lows are not new extremes. No index membership is inferred.
    """
    return _sector_metrics(bars, members, benchmark, periods, details=True)


def _sector_metrics(bars, members, benchmark, periods, *, details):
    panel = _market_panel(bars, members, benchmark, periods)
    periods = int(periods)
    missing = panel.columns[panel.isna().any()]
    if len(missing):
        raise ValueError(f"Sector comparison needs a complete fixed universe: {list(missing)}")
    changes = _price_change(panel, panel.shift(periods)).iloc[periods:]
    base = changes.pop(benchmark)
    groups = changes.T.groupby(members)
    out = groups.mean().T.rename_axis(columns="sector").stack().rename("sector_return").to_frame()
    breadth = changes.gt(0).T.groupby(members).mean().T
    out["advance_fraction"] = breadth.rename_axis(columns="sector").stack()
    if details:
        closes = panel.drop(columns=benchmark)
        prior = closes.shift().rolling(periods)
        measures = {
            "median_return": groups.median(),
            "return_dispersion": groups.std(ddof=0),
            "outperform_fraction": changes.gt(base, axis=0).T.groupby(members).mean(),
            "above_mean_fraction": closes.gt(prior.mean()).T.groupby(members).mean(),
            "new_high_count": closes.gt(prior.max()).T.groupby(members).sum(),
            "new_low_count": closes.lt(prior.min()).T.groupby(members).sum(),
        }
        for name, values in measures.items():
            out[name] = values.T.rename_axis(columns="sector").stack()
    out = out.reset_index()
    out["member_count"] = out["sector"].map(groups.size())
    out["benchmark_return"] = out["bar_end"].map(base)
    out["excess_return"] = out["sector_return"] - out["benchmark_return"]
    out["rank"] = (
        out.groupby("bar_end")["sector_return"].rank(method="min", ascending=False).astype(int)
    )
    out["rank_change"] = -out.groupby("sector")["rank"].diff().astype("Int64")
    return out.sort_values(["bar_end", "rank", "sector"], ignore_index=True)
