"""Private JSON-in, base64-out worker for optional PyOmnix charts."""

import base64
import io
import json
import sys
import warnings
from datetime import datetime

import matplotlib as mpl
import numpy as np
from matplotlib import dates, font_manager, ticker
from matplotlib.colors import LinearSegmentedColormap
from pyomnix.data_process import DataManipulator

_INK = "#193749"
_MUTED = "#506879"
_TEAL = "#007961"
_BLUE = "#485ba0"
_RUST = "#b14b2a"
_GRID = "#dce5e8"
_PALETTE = [_TEAL, _BLUE, _RUST, "#974c88", "#ae7700", "#0087a4"]


def _canvas(plot, heights, *, share=True, height=14):
    count = len(heights)
    fig, axes, params = DataManipulator.init_canvas(
        count,
        1,
        24,
        height,
        headless=True,
        sharex=share,
        dpi=170,
        gridspec_kw={"height_ratios": heights},
        sub_adj=(0.105, 1.45 / height, 0.965, 1 - 3.1 / height, 0, 0.55),
    )
    axes = np.atleast_1d(axes)
    for ax in axes:
        DataManipulator.polish_axes(ax, grid=False)
        ax.spines[:].set_visible(False)
        ax.tick_params(which="both", length=0, pad=6, labelsize=8, colors=_MUTED)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=_GRID, linewidth=0.55)
        ax.margins(x=0, y=0.1)
        ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=4))
    meta = "OMNIFINAN     /     " + plot["kind"].upper()
    fig.text(0.04, 1 - 0.72 / height, meta, color=_TEAL, size=9, weight="bold")
    fig.text(0.04, 1 - 1.73 / height, plot["title"], color=_INK, size=16, weight="bold")
    fig.text(0.04, 0.32 / height, plot["note"], color=_MUTED, size=8)
    first, last = plot["times"][0], plot["times"][-1]
    fig.text(
        0.965,
        1 - 0.72 / height,
        f"{first[:10]}   —   {last[:10]}",
        color=_MUTED,
        size=9,
        ha="right",
    )
    return fig, axes, params


def _dates(ax, times):
    x = dates.date2num([datetime.fromisoformat(t) for t in times])
    locator = dates.AutoDateLocator(minticks=4, maxticks=10)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(dates.ConciseDateFormatter(locator))
    return x


def _heading(ax, text):
    ax.set_title(text, loc="left", fontsize=9, color=_INK, weight="bold", pad=8)


def _line(ax, x, y, params, **options):
    style = params.copy()
    style.update(linewidth=1.35, linestyle="-", marker=None, alpha=1, **options)
    values = np.asarray(y, dtype=float)
    ax.plot(x, values, **style)
    # Mark singletons between missing observations, including at the ends.
    valid = np.isfinite(values)
    single = valid & ~np.r_[False, valid[:-1]] & ~np.r_[valid[1:], False]
    if single.any():
        ax.scatter(x[single], values[single], s=10, color=style["color"])


def _legend(ax, n):
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(0, 1.01),
        ncols=n,
        borderaxespad=0,
        frameon=False,
        fontsize=8,
        labelcolor=_INK,
    )


def _performance(plot):
    fig, (ax, draw), params = _canvas(plot, [2.3, 1])
    x = _dates(draw, plot["times"])
    for i, key in enumerate(("strategy", "benchmark")):
        y = plot[key]
        _line(ax, x, y, params[0, 0, i], color=_PALETTE[i], label=f"{key.title()}   {y[-1]:+.2%}")
        ax.scatter(x[-1], y[-1], s=12, color=_PALETTE[i], clip_on=False)
    _legend(ax, 2)
    delta = (plot["strategy"][-1] - plot["benchmark"][-1]) * 100
    ax.text(
        1,
        1.05,
        f"Difference   {delta:+.2f} pp",
        ha="right",
        transform=ax.transAxes,
        size=10,
        weight="bold",
        color=_RUST if delta < 0 else _TEAL,
    )
    dd = np.array(plot["drawdown"])
    draw.fill_between(x, dd, 0, color="#fae6dc", lw=0)
    _line(draw, x, dd, params[1, 0, 0], color=_RUST)
    low = dd.argmin()
    draw.scatter(x[low], dd[low], color=_RUST, s=14)
    _heading(draw, f"Drawdown    /    Worst {dd[low]:.2%} on {plot['times'][low][:10]}")
    for panel in (ax, draw):
        panel.yaxis.set_major_formatter(ticker.PercentFormatter(1))
        panel.axhline(0, color="#9aaeb8", lw=0.7)
    return fig


def _candles(plot):
    fig, (ax, vol), params = _canvas(plot, [2.5, 1])
    x = _dates(vol, plot["times"])
    opening, high, low, close, volume = np.asarray(plot["ohlcv"]).T
    colors = np.where(close >= opening, _TEAL, _RUST)
    width = 0.72 * np.diff(x).min()
    ax.vlines(x, low, high, color=colors, lw=0.7)
    ax.bar(x, close - opening, bottom=opening, width=width, color=colors)
    ax.hlines(close, x - width / 2, x + width / 2, colors=colors, lw=0.7)
    vol.bar(x, volume, width=width, color=colors, alpha=0.7)
    # Candle bodies extend beyond their timestamps. Keep ticks inside the sample.
    ticks = vol.get_xticks()
    vol.set_xticks(ticks[(ticks >= x[0]) & (ticks <= x[-1])])
    vol.yaxis.set_major_formatter(ticker.EngFormatter(places=None))
    unit = plot["volume_unit"]
    _heading(vol, f"Volume   /   {unit}" if unit else "Volume")
    for i, (key, values) in enumerate(plot["overlays"].items()):
        _line(ax, x, values, params[0, 0, i], color=[_BLUE, "#ac7900"][i], label=key.upper())
    if plot["overlays"]:
        _legend(ax, 2)
    else:
        _heading(ax, "Open  /  High  /  Low  /  Close")
    return fig


def _relative(plot):
    series = plot["lines"]
    rows = (len(series) + 2) // 3
    height = 14 + rows * 0.65
    fig, (ax,), params = _canvas(plot, [1], height=height)
    ax.set_position([0.105, 1.45 / height, 0.86, 9.5 / height])
    x = _dates(ax, plot["times"])
    ax.axhline(100, lw=0.7, color=_MUTED)
    for i, (name, values) in enumerate(series.items()):
        color = (
            _PALETTE[i]
            if len(series) <= len(_PALETTE)
            else mpl.colormaps["turbo"]((i + 0.5) / len(series))
        )
        _line(ax, x, values, params[0, 0, i % 2], color=color, label=f"{name}   {values[-1]:.2f}")
    _legend(ax, 3)
    return fig


def _macro(plot):
    panels = plot["panels"]
    fig, axes, params = _canvas(plot, [1] * len(panels), height=5 + 5 * len(panels))
    for i, (panel, ax) in enumerate(zip(panels, axes, strict=True)):
        x = _dates(ax, panel["times"])
        ax.yaxis.set_major_formatter(ticker.EngFormatter(places=None))
        _heading(ax, panel["label"])
        _line(ax, x, panel["values"], params[i, 0, 0], color=_PALETTE[i % len(_PALETTE)])
    return fig


def _factor(plot):
    fig, (ax, daily), _ = _canvas(plot, [1, 1], share=False, height=16)
    y = np.array(plot["means"])
    labels = [f"Q{i}  ({n} days)" for i, n in enumerate(plot["counts"], 1)]
    ax.bar(labels, y, color=np.where(y >= 0, _TEAL, _RUST), width=0.56)
    ax.axhline(0, lw=0.7, color=_MUTED)
    ax.yaxis.set_major_formatter(ticker.PercentFormatter(1))
    _heading(ax, "Mean forward return   /   Low to high score")
    x = _dates(daily, plot["times"])
    ic = np.array(plot["ic"], dtype=float)
    daily.scatter(x, ic, s=9, color=_BLUE, alpha=0.75, linewidth=0)
    daily.axhline(0, color=_MUTED, lw=0.7)
    daily.set_ylim(-1.05, 1.05)
    _heading(
        daily,
        f"Daily rank IC   /   Mean {np.nanmean(ic):+.3f}   /   "
        f"{np.isfinite(ic).sum()} of {len(ic)} days",
    )
    return fig


def _heatmap(plot):
    values = np.array(plot["values"])
    corr = plot["kind"] == "correlation"
    fig, (ax,), _ = _canvas(plot, [1], height=max(14, 7 + len(values) * 0.85))
    ax.grid(False)
    if corr:
        fig.set_figwidth(max(fig.get_figwidth(), len(values) * 0.62))
    ax.set_position([0.23, 0.13, 0.735, 0.6 if corr else 0.66])
    cmap = LinearSegmentedColormap.from_list("finance", [_RUST, "#f4f7f7", _TEAL])
    limit = 1 if corr else np.abs(values).max()
    ax.imshow(values, aspect="auto", cmap=cmap, vmin=-limit, vmax=limit, interpolation="none")
    ax.set_yticks(range(len(values)), plot["rows"])
    ax.set_xticks(
        range(len(plot["columns"])),
        plot["columns"],
        rotation=35 if corr else 0,
        ha="left" if corr else "center",
        rotation_mode="anchor",
    )
    ax.xaxis.tick_top()
    for (i, j), value in np.ndenumerate(values):
        text = f"{value:.2f}" if corr else f"{value:+.2%}"
        ax.text(
            j,
            i,
            text,
            ha="center",
            va="center",
            size=8,
            color="white" if abs(value) > limit * 0.65 else _INK,
        )
    return fig


def _image(plot, fmt):
    renderers = {
        "candles": _candles,
        "performance": _performance,
        "relative": _relative,
        "factor": _factor,
        "macro": _macro,
        "correlation": _heatmap,
        "returns": _heatmap,
    }
    fig = renderers[plot["kind"]](plot)
    out = io.BytesIO()
    fig.savefig(
        out,
        format=fmt,
        bbox_inches="tight",
        pad_inches=0.22,
        metadata={"Date": None} if fmt == "svg" else None,
    )
    fig.clear()
    return base64.b64encode(out.getvalue()).decode("ascii")


if __name__ == "__main__":
    # All settings below are private to this render batch. Treat labels as plain text.
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    cjk = ["Microsoft YaHei", "Noto Sans CJK SC", "PingFang SC", "SimHei"]
    mpl.rcParams.update(
        {
            "font.family": ["DejaVu Sans", *(f for f in cjk if f in fonts)],
            "text.usetex": False,
            "text.parse_math": False,
            "svg.hashsalt": "omnifinan",
        }
    )
    warnings.filterwarnings("error", message="Glyph .* missing from font")
    json.dump([_image(plot, sys.argv[1]) for plot in json.load(sys.stdin)], sys.stdout)
