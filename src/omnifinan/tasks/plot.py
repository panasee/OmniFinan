"""Financial plot contracts. Only the isolated renderer imports PyOmnix."""

import base64
import json
import os
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pandas as pd

from ..analysis.factor_mining import daily_ic
from ..research.market import _aligned_returns, _ordered_bars, _price_change
from ..research.technicals import _prices

_MIN_POINTS = 2
_HORIZONS = (1, 5, 20, 60)
_QUINTILES = 5


def _dates(frame, x):
    if int(x in frame) + frame.index.names.count(x) != 1:
        raise ValueError("Chart x must identify one column or named index level")
    times = frame[x] if x in frame else frame.index.get_level_values(x)
    if pd.api.types.infer_dtype(times) not in {"datetime64", "datetime", "date", "string"}:
        raise ValueError("Chart x must contain dates or timestamps")
    index = pd.DatetimeIndex(pd.to_datetime(times, utc=True, format="ISO8601"))
    if index.hasnans or index.has_duplicates:
        raise ValueError("Chart x timestamps must be non-null and unique")
    return index.tz_localize(None)


def _require(frame, *columns):
    if missing := set(columns).difference(frame.columns):
        raise ValueError(f"Missing plot columns: {sorted(missing)}")


def _numeric(frame, *columns):
    _require(frame, *columns)
    values = frame[list(columns)]
    if (
        any(dtype.kind not in "iuf" for dtype in values.dtypes)
        or not np.isfinite(values.to_numpy(dtype=float, na_value=np.nan)).all()
    ):
        raise ValueError(f"Expected finite numeric values for {columns}")


def _points(values):
    # Explicit gaps survive strict JSON transport and break the rendered path.
    if values.dtype.kind not in "iuf":
        raise ValueError("Plot values must be numeric")
    values = values.to_numpy(dtype=float, na_value=np.nan)
    if np.isinf(values).any() or np.isfinite(values).sum() < _MIN_POINTS:
        raise ValueError("Need at least two observations and no infinite values per series")
    return [None if np.isnan(v) else float(v) for v in values]


def _times(index):
    if len(index) < _MIN_POINTS:
        raise ValueError("Need at least two dates")
    return [x.isoformat() for x in index]


def _performance(frame):
    fields = ("equity", "bench_equity", "drawdown")
    _numeric(frame, *fields)
    dates = _dates(frame, "session_date")
    daily = frame.set_index(dates).sort_index()
    expected = daily.equity / daily.equity.cummax().clip(lower=1) - 1
    if (daily[["equity", "bench_equity"]] <= 0).any().any() or not np.allclose(
        daily.drawdown, expected, atol=1e-10, rtol=1e-8
    ):
        raise ValueError("Expected positive equity and drawdown from the full path starting at 1")
    return dict(
        times=_times(daily.index),
        strategy=(daily.equity - 1).tolist(),
        benchmark=(daily.bench_equity - 1).tolist(),
        drawdown=daily.drawdown.tolist(),
        note="Cumulative return from 1  /  Session dates",
    )


def _candles(frame):
    _numeric(frame, "open", "high", "low", "close", "volume")
    bars = _ordered_bars(frame, 1)
    if bars.instrument_id.nunique() != 1:
        raise ValueError("Candles require one instrument")
    prices = _prices(bars, include_volume=True)
    if not bars.open.between(prices.low, prices.high).all():
        raise ValueError("Expected low <= open <= high")
    overlays = {k: _points(bars[k]) for k in ("sma", "ema") if k in bars}
    return dict(
        times=_times(bars.bar_end),
        ohlcv=bars[["open", "high", "low", "close", "volume"]].to_numpy(float).tolist(),
        overlays=overlays,
        volume_unit=str(bars.volume_unit.iloc[0]) if "volume_unit" in bars else "",
        note=f"{bars.instrument_id.iloc[0]}  /  {bars.price_basis.iloc[0]}  /  Bar end UTC",
    )


def _assets(frame, kind):
    _numeric(frame, "close")
    if "currency" in frame and frame.currency.nunique() != 1:
        raise ValueError("Comparison requires one currency")
    changes = _aligned_returns(frame, 1)
    if changes.shape[1] < _MIN_POINTS or not np.isfinite(changes).all().all():
        raise ValueError("Need multiple instruments with finite aligned returns")
    note = f"{frame.price_basis.iloc[0]}  /  Bar end UTC"
    if kind == "correlation":
        matrix = changes.corr()
        if not np.isfinite(matrix).all().all():
            raise ValueError("Correlation needs at least two returns per asset with variation")
        note = f"Pearson  /  {len(changes)} aligned one-bar returns  /  {note}"
        times = [changes.index[0].isoformat(), changes.index[-1].isoformat()]
    else:
        prices = (
            frame.assign(bar_end=pd.to_datetime(frame.bar_end, utc=True))
            .pivot(index="bar_end", columns="instrument_id", values="close")
            .sort_index()
        )
        if kind == "relative":
            return dict(
                times=_times(prices.index),
                lines={k: _points(v / v.iloc[0] * 100) for k, v in prices.items()},
                note=f"First close = 100  /  {note}",
            )
        if len(prices) <= max(_HORIZONS):
            raise ValueError("Trailing returns require at least 61 aligned closes")
        matrix = pd.DataFrame(
            {
                ("1 bar" if n == 1 else f"{n} bars"): _price_change(
                    prices.iloc[-1], prices.iloc[-n - 1]
                )
                for n in _HORIZONS
            }
        )
        times = [prices.index[-max(_HORIZONS) - 1].isoformat(), prices.index[-1].isoformat()]
        note = f"Trailing close-to-close returns  /  {note}"
    return dict(
        rows=matrix.index.tolist(),
        columns=matrix.columns.tolist(),
        values=matrix.to_numpy(float).tolist(),
        times=times,
        note=note,
    )


def _macro(frame):
    _require(frame, "series_id", "observation_date", "value")
    if frame.series_id.isna().any():
        raise ValueError("Missing macro series ID")
    if "vintage_end" in frame and frame.vintage_end.nunique(dropna=False) > 1:
        raise ValueError("Supply one macro_snapshot at a common cutoff")
    panels = []
    for name, group in frame.groupby("series_id", observed=True):
        dates = _dates(group, "observation_date")
        values = group.set_index(dates).sort_index().value
        unit = None
        if "unit" in group:
            if group.unit.nunique(dropna=False) > 1:
                raise ValueError("Cannot combine different units within a macro series")
            unit = group.unit.iloc[0]
        label = f"{name}  /  {unit if pd.notna(unit) else 'unit unspecified'}"
        panels.append(dict(label=label, times=_times(values.index), values=_points(values)))
    return dict(
        panels=panels,
        note="Observation dates  /  Not release dates",
        times=[min(p["times"][0] for p in panels), max(p["times"][-1] for p in panels)],
    )


def _factor(frame):
    _require(frame, "sample", "session_date", "instrument_id")
    _numeric(frame, "score", "forward_return")
    if frame["sample"].isna().any() or frame["sample"].nunique() != 1:
        raise ValueError("Select exactly one validation sample for factor diagnostics")
    pairs = frame.copy()
    pairs["session_date"] = pd.to_datetime(pairs.session_date, format="ISO8601", utc=True)
    if (
        pairs[["session_date", "instrument_id"]].isna().any().any()
        or pairs.duplicated(["session_date", "instrument_id"]).any()
    ):
        raise ValueError("Expected unique, identified factor observations")
    by_day = pairs.groupby("session_date")
    if by_day.size().min() < _QUINTILES:
        raise ValueError("Quintiles require at least five instruments per day")
    # Put ties together at the midpoint of their combined rank interval.
    rank = by_day.score.rank(method="average")
    buckets = ((rank - 0.5) * _QUINTILES / by_day.score.transform("size")).astype(int)
    groups = pairs.groupby(["session_date", buckets]).forward_return.mean().unstack()
    if groups.shape[1] != _QUINTILES:
        raise ValueError("Not all five factor groups have observations")
    varied = by_day[["score", "forward_return"]].transform("nunique").gt(1).all(axis=1)
    ic = daily_ic(
        pairs[varied],
        "score",
        label_col="forward_return",
        date_col="session_date",
        method="spearman",
        min_obs=2,
    ).reindex(groups.index)
    return dict(
        times=_times(groups.index),
        ic=_points(ic),
        means=groups.mean().tolist(),
        counts=groups.count().tolist(),
        note=f"{pairs['sample'].iloc[0]}  /  Equal day weights  /  Forward labels only",
    )


_TITLES = {
    "candles": "Price and volume",
    "relative": "Normalized closes",
    "performance": "Strategy and benchmark",
    "macro": "Macro observations",
    "factor": "Factor diagnostics",
    "correlation": "Return correlation",
    "returns": "Trailing returns",
}


def _prepare(frame, *, kind, title=None, instruments=None, sample=None):
    if not isinstance(kind, str) or kind not in _TITLES:
        raise ValueError(f"Choose plot kind from {list(_TITLES)}")
    if title is not None and (not isinstance(title, str) or not title.strip()):
        raise ValueError("Expected a nonempty plot title")
    if not isinstance(frame, pd.DataFrame) or frame.empty or not frame.columns.is_unique:
        raise ValueError("Expected a nonempty DataFrame with unique columns")
    if instruments is not None:
        if (
            kind in {"factor", "performance", "macro"}
            or not isinstance(instruments, (list, tuple))
            or not instruments
            or not all(isinstance(k, str) and k.strip() for k in instruments)
            or len(set(instruments)) != len(instruments)
        ):
            raise ValueError("Use unique instruments for a bar chart only")
        _require(frame, "instrument_id")
        frame = frame[frame.instrument_id.isin(instruments)]
        if frame.instrument_id.nunique() != len(instruments):
            raise ValueError("Unknown plot instrument")
    if sample is not None:
        if kind != "factor" or sample not in ("in_sample", "out_of_sample"):
            raise ValueError("Use sample only for in_sample or out_of_sample factor plots")
        _require(frame, "sample")
        frame = frame[frame["sample"] == sample]
    builders = dict(candles=_candles, performance=_performance, macro=_macro, factor=_factor)
    data = builders[kind](frame) if kind in builders else _assets(frame, kind)
    return dict(kind=kind, title=title or _TITLES[kind], **data)


def _render(plots, fmt):
    if fmt not in ("png", "svg"):
        raise ValueError("Expected format 'png' or 'svg'")
    if find_spec("pyomnix") is None:
        raise ImportError("Financial plots require the optional dependency omnifinan[plot]")
    # PyOmnix 2.0 sets process-wide logging and exception hooks on import.
    # Batch all charts in a single private process, passing only strict JSON.
    worker = Path(__file__).with_name("_renderer.py")
    env = dict(os.environ, PYOMNIX_LOG_STREAM="stderr", PYOMNIX_DISABLE_FILE_LOG="1")
    result = subprocess.run(
        [sys.executable, "-X", "utf8", str(worker), fmt],
        input=json.dumps(plots, allow_nan=False).encode(),
        env=env,
        capture_output=True,
        check=False,
    )
    if result.returncode:
        raise RuntimeError(f"Financial plot failed: {result.stderr.decode('utf-8', 'replace')}")
    images = json.loads(result.stdout)
    if not isinstance(images, list) or len(images) != len(plots):
        raise RuntimeError("Invalid plot response")
    return images


def render_plot(frame: pd.DataFrame, *, kind: str, title=None, format="png", **selection) -> bytes:
    """Render a complete research table to PNG or SVG bytes using omnifinan[plot].

    Choose candles, relative, correlation or returns for final bars, performance
    for a full daily backtest, macro for a single snapshot, or factor for one
    validation sample's labels. Select instruments on bars and sample on labels.
    """
    plot = _prepare(frame, kind=kind, title=title, **selection)
    return base64.b64decode(_render([plot], format)[0], validate=True)
