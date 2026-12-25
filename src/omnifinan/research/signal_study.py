"""Descriptive next-open outcomes of signals observed at completed bar closes."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .market import _ordered_bars
from .technicals import price_structure
from .validation import _LABEL

_LEVEL = {
    "breakout": "resistance",
    "breakdown": "support",
    "support_touch": "support",
    "resistance_touch": "resistance",
}


@dataclass(frozen=True)
class SignalStudyResult:
    """Instrument-level comparisons and all triggered events, including unfinished ones."""

    summary: pd.DataFrame
    events: pd.DataFrame


def _signals(bars, signal, window, signal_col):
    if signal_col is not None:
        if signal is not None or window is not None:
            raise ValueError("Use signal_col alone or signal with an optional window")
        if not isinstance(signal_col, str) or not signal_col.strip() or signal_col not in bars:
            raise ValueError("signal_col must name a column in bars")
        if _LABEL.search(signal_col):
            raise ValueError("A forward label cannot be a signal")
        values = bars[signal_col]
        if not pd.api.types.is_bool_dtype(values) and not all(
            isinstance(v, (bool, np.bool_)) for v in values.dropna()
        ):
            raise ValueError("signal_col must contain only booleans or missing values")
        return bars.assign(active=values.astype("boolean"), level=np.nan)

    if not isinstance(signal, str) or signal not in _LEVEL:
        raise ValueError(f"Choose a signal from {tuple(_LEVEL)} or supply signal_col")
    structure = price_structure(bars, windows=(window,))
    keys = ["instrument_id", "bar_end"]
    levels = structure.set_index(keys)
    # Align by instrument and instant even when callers reuse row labels.
    fields = levels[[_LEVEL[signal]]].rename(columns={_LEVEL[signal]: "level"})
    if signal in ("breakout", "breakdown"):
        fields["active"] = levels[signal]
    out = bars.join(fields, on=keys, validate="one_to_one")
    low, high = out["low"].astype(float), out["high"].astype(float)
    if not out["open"].between(low, high).all():
        raise ValueError("Expected low <= open <= high")
    if signal.endswith("_touch"):
        touched = out["level"].between(low, high)
        out["active"] = touched.astype("boolean").where(out["level"].notna())
    return out


def _overlaps(events: pd.DataFrame) -> None:
    # With a fixed horizon, entry and exit times are both monotone. Only
    # adjacent complete events need comparison to mark both sides of overlaps.
    done = events.loc[events["status"].eq("complete")]
    starts, ends = done["entry_at"], done["exit_at"]
    events["overlaps"] = (starts.lt(ends.shift()) | ends.gt(starts.shift(-1))).astype("boolean")
    keep = []
    last_exit = None
    for start, end in zip(starts, ends, strict=True):
        take = last_exit is None or start >= last_exit
        keep.append(take)
        if take:
            last_exit = end
    events["selected_nonoverlap"] = pd.Series(keep, index=done.index, dtype="boolean")


def _study(frame, identity, periods):
    prices = frame["open"].shift(-1)
    closes = frame["close"].shift(-periods)
    outcomes = closes / prices - 1
    known = frame["active"].notna()
    baseline = outcomes[known & closes.notna()]
    rows = pd.DataFrame(
        {
            **identity,
            "signal_at": frame["bar_end"],
            "signal_low": frame.get("low"),
            "signal_high": frame.get("high"),
            "signal_close": frame["close"],
            "level": frame["level"],
            "entry_at": frame["bar_start"].shift(-1),
            "entry_price": prices,
            "exit_at": frame["bar_end"].shift(-periods),
            "exit_price": closes,
            "forward_return": outcomes,
            "status": np.select(
                [prices.isna(), closes.isna()],
                ["missing_entry", "missing_exit"],
                default="complete",
            ),
        }
    )
    events = rows.loc[frame["active"]].copy()
    _overlaps(events)
    returns = events["forward_return"].dropna()
    mean_return, baseline_mean = returns.mean(), baseline.mean()
    summary = {
        **identity,
        "known_count": known.sum(),
        "event_count": len(events),
        "complete_count": len(returns),
        "incomplete_count": len(events) - len(returns),
        "overlap_count": events["overlaps"].sum(),
        "nonoverlap_count": events["selected_nonoverlap"].sum(),
        "mean_return": mean_return,
        "win_rate": returns.gt(0).mean(),
        "baseline_count": len(baseline),
        "baseline_mean_return": baseline_mean,
        "incremental_return": mean_return - baseline_mean,
    }
    return summary, events


def signal_study(
    bars: pd.DataFrame,
    *,
    signal: str | None = None,
    window: int | None = None,
    signal_col: str | None = None,
    periods: int = 5,
) -> SignalStudyResult:
    """Compare subsequent returns at signal closes with all eligible closes per instrument.

    Pass data.bars(...).require_complete().frame. Choose a price_structure signal
    (breakout, breakdown, support_touch or resistance_touch) and one prior window
    of at least two bars (default 20). A touch requires low <= level <= high,
    including closes through the level but excluding gaps that skip it. Or pass
    only signal_col for a boolean column already known at each close. Mark unknown
    states, including external warm-up, as null. The caller must verify timing.

    After a signal on bar t, enter at the open of t+1 and exit at the close
    of t+periods. Adjacent bars may share a boundary timestamp. All returns are
    simple long-side changes in the supplied price basis before costs, even for
    breakdowns. Mark and index prices cannot serve as execution prices. Terminal
    events without an entry or exit keep their known fields.

    mean_return and win_rate (strictly positive fraction) include every complete
    True event. baseline_mean_return uses the same execution and horizon for
    every complete known state, True or False. incremental_return is the former
    mean minus the latter. Empty samples have null statistics. overlaps marks
    both sides of intersecting complete holding windows. selected_nonoverlap
    greedily keeps the earliest events with no shared holding bars. Neither
    count establishes statistical independence or out-of-sample effectiveness.
    """
    ordered = _ordered_bars(bars.reset_index(drop=True), periods).reset_index(drop=True)
    if ordered["price_basis"].isin(["mark", "index"]).any():
        raise ValueError("Use traded bars for execution, not mark or index prices")
    if "open" not in ordered or pd.api.types.is_bool_dtype(ordered["open"]):
        raise ValueError("Expected numeric open prices")
    opening = pd.to_numeric(ordered["open"], errors="raise")
    if opening.isna().any() or not np.isfinite(opening).all() or opening.le(0).any():
        raise ValueError("Expected finite positive open prices")
    ordered["open"] = opening
    if signal_col is None and window is None:
        window = 20
    panel = _signals(ordered, signal, window, signal_col)
    summaries, events = [], []
    for name, group in panel.groupby("instrument_id", observed=True, sort=False):
        identity = {
            "instrument_id": name,
            "price_basis": group["price_basis"].iloc[0],
            "signal": signal_col if signal_col is not None else signal,
            "window": window,
            "periods": int(periods),
        }
        if "interval" in group:
            identity["interval"] = group["interval"].iloc[0]
        summary, matched = _study(group, identity, int(periods))
        summaries.append(summary)
        events.append(matched)
    return SignalStudyResult(pd.DataFrame(summaries), pd.concat(events, ignore_index=True))
