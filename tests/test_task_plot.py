"""Offline finance templates and isolation from Agent stdout and caller state."""

import base64
import json
import logging
import os
import re
import subprocess
import sys
from html import escape
from importlib.util import find_spec
from xml.etree import ElementTree

import numpy as np
import pandas as pd
import pytest

from omnifinan import catalog, tasks
from omnifinan.tasks import plot


def _bars():
    end = pd.date_range("2025-01-01", periods=61, tz="UTC")
    close = np.arange(100.0, 161.0)
    bars = pd.DataFrame(
        dict(
            instrument_id="A",
            bar_start=end - pd.Timedelta(hours=1),
            bar_end=end,
            is_final=True,
            price_basis="trade",
            currency="USD",
            open=close - 1,
            high=close + 5,
            low=close - 7,
            close=close,
            volume=120,
            sma=[np.nan, *close[1:]],
        )
    )
    return pd.concat([bars, bars.assign(instrument_id="B", close=close[::-1])], ignore_index=True)


def _daily():
    return pd.DataFrame(
        dict(
            session_date=["2025-01-03", "2025-01-01", "2025-01-02"],
            equity=[0.99, 1.0, 1.1],
            bench_equity=[1.05, 1.0, 1.02],
            drawdown=[-0.1, 0, 0],
        )
    )


def _labels():
    return pd.DataFrame(
        dict(
            session_date=np.repeat(["2024-01-01", "2025-01-01", "2025-01-02", "2025-01-03"], 5),
            instrument_id=list("ABCDE") * 4,
            score=[1, 2, 3, 4, 5] * 3 + [1] * 5,
            forward_return=[0.5] * 5 + [0.01, 0.02, 0.03, 0.04, 0.05] * 3,
            sample=["in_sample"] * 5 + ["out_of_sample"] * 15,
        )
    )


def _macro():
    return pd.DataFrame(
        dict(
            series_id=["AA"] * 3 + ["BB"] * 3,
            observation_date=["2025-01-01", "2025-02-01", "2025-03-01"] * 2,
            value=[1.0, np.nan, 2.0, 11.0, 12.0, 13.0],
            unit=["USD"] * 3 + ["percent"] * 3,
        )
    )


def test_candles_keep_real_extremes_and_indicator_warmup():
    bars = _bars()
    before = bars.copy()
    candle = plot._prepare(bars.iloc[::-1], kind="candles", instruments=["A"])
    assert candle["ohlcv"][0] == [99, 105, 93, 100, 120]
    assert candle["overlays"]["sma"][:2] == [None, 101]
    assert candle["times"][0] == "2025-01-01T00:00:00+00:00"
    pd.testing.assert_frame_equal(bars, before)
    with pytest.raises(ValueError, match="one instrument"):
        tasks.render_plot(bars, kind="candles")
    with pytest.raises(ValueError, match="open"):
        tasks.render_plot(bars.assign(open=1), kind="candles", instruments=["A"])
    with pytest.raises(ValueError, match="volume"):
        tasks.render_plot(bars.assign(volume=-1), kind="candles", instruments=["A"])


def test_aligned_comparisons_use_prices_and_one_bar_returns():
    bars = _bars()
    lines = plot._prepare(bars, kind="relative")["lines"]
    assert [lines["A"][0], lines["A"][-1], lines["B"][-1]] == [100, 160, 62.5]
    price = bars.pivot(index="bar_end", columns="instrument_id", values="close")
    corr = plot._prepare(bars, kind="correlation")
    np.testing.assert_allclose(corr["values"], price.pct_change(fill_method=None).corr())
    heat = plot._prepare(bars, kind="returns")
    assert heat["rows"] == ["A", "B"]
    np.testing.assert_allclose(heat["values"][0], [160 / (160 - n) - 1 for n in (1, 5, 20, 60)])
    with pytest.raises(ValueError, match="aligned"):
        tasks.render_plot(bars.iloc[1:], kind="relative")
    with pytest.raises(ValueError, match="basis"):
        tasks.render_plot(bars.assign(price_basis=bars.instrument_id), kind="correlation")
    with pytest.raises(ValueError, match="variation"):
        tasks.render_plot(bars.assign(close=100), kind="correlation")
    with pytest.raises(ValueError, match="Unknown"):
        tasks.render_plot(bars, kind="relative", instruments=["A", "Z"])


def test_performance_dates_and_drawdown_are_checked():
    daily = _daily()
    path = plot._prepare(daily.set_index("session_date"), kind="performance")
    np.testing.assert_allclose(path["strategy"], [0, 0.1, -0.01])
    np.testing.assert_allclose(path["benchmark"], [0, 0.02, 0.05])
    assert path["drawdown"] == [0, 0, -0.1]
    with pytest.raises(ValueError, match="drawdown"):
        tasks.render_plot(daily.assign(drawdown=0), kind="performance")
    with pytest.raises(ValueError, match="unique"):
        tasks.render_plot(daily.assign(session_date="2025-01-01"), kind="performance")


def test_macro_preserves_nulls_separate_units_and_snapshot():
    frame = _macro()
    panels = plot._prepare(frame, kind="macro")["panels"]
    assert panels[0]["values"] == [1, None, 2]
    assert "USD" in panels[0]["label"] and "percent" in panels[1]["label"]
    with pytest.raises(ValueError, match="cutoff"):
        tasks.render_plot(frame.assign(vintage_end=["2025-10-01", "2025-11-01"] * 3), kind="macro")
    with pytest.raises(ValueError, match="unique"):
        tasks.render_plot(pd.concat([frame, frame]), kind="macro")


def test_factor_excludes_other_sample_and_keeps_ties_and_undefined_ic():
    labels = _labels()
    with pytest.raises(ValueError, match="one validation sample"):
        tasks.render_plot(labels, kind="factor")
    info = plot._prepare(labels, kind="factor", sample="out_of_sample")
    assert info["counts"] == [2, 2, 3, 2, 2]
    np.testing.assert_allclose(info["means"], [0.01, 0.02, 0.03, 0.04, 0.05])
    np.testing.assert_allclose(info["ic"][:2], [1, 1])
    assert info["ic"][-1] is None


def test_plot_errors_do_not_switch_to_svg(monkeypatch):
    with pytest.raises(ValueError, match="format"):
        tasks.render_plot(_daily(), kind="performance", format="pdf")
    with pytest.raises(ValueError, match="plot kind"):
        tasks.render_plot(_daily(), kind="other")
    monkeypatch.setattr(plot, "find_spec", lambda name: None)
    with pytest.raises(ImportError, match=r"omnifinan\[plot\]"):
        tasks.render_plot(_daily(), kind="performance")


def test_mixed_report_full_tables_isolated_png_and_html_escaping():
    frames = {"bars": _bars(), "daily": _daily(), "macro": _macro(), "labels": _labels()}
    steps = {
        k: dict(call=k, summary=catalog.summarize(v, limit=0), quality=[])
        for k, v in frames.items()
    }
    job = tasks.TaskResult(
        results=frames, report=dict(steps=steps, sources={}, version=1, library_version="test")
    )
    unsafe = 'A & B </script><img src="bad">'
    charts = [
        dict(step="bars", table="frame", kind="candles", instruments=["A"]),
        dict(step="daily", table="frame", x="session_date", y="equity"),
        dict(step="daily", table="frame", kind="performance", title=unsafe),
        dict(step="macro", table="frame", kind="macro"),
        dict(step="labels", table="frame", kind="factor", sample="out_of_sample"),
        *(dict(step="bars", table="frame", kind=k) for k in ("correlation", "relative", "returns")),
    ]
    with pytest.raises(ValueError, match="options"):
        tasks.render_html(job, charts=[dict(charts[0], x="bad")])
    if find_spec("pyomnix") is None:
        with pytest.raises(ImportError, match="plot"):
            tasks.render_html(job, charts=charts)
        return
    state = (logging.getLoggerClass(), sys.excepthook, sys.modules.get("pyomnix"))
    html = tasks.render_html(job, charts=charts)
    assert (logging.getLoggerClass(), sys.excepthook, sys.modules.get("pyomnix")) == state
    assert escape(unsafe) in html and unsafe not in html
    assert "img-src data:;" in html and 'src="http' not in html
    assert html.index("<img") < html.index("<svg") < html.index(escape(unsafe))
    images = re.findall('src="data:image/png;base64,([^"]+)"', html)
    assert len(images) == len(charts) - 1
    for image in images:
        assert base64.b64decode(image, validate=True).startswith(b"\x89PNG\r\n\x1a\n")


def test_fresh_process_json_after_plot_and_cli_schema(tmp_path):
    env = dict(os.environ, OMNIX_PATH=str(tmp_path), PYOMNIX_LOG_STREAM="stdout")
    schema = subprocess.run(
        [sys.executable, "-m", "omnifinan.tasks", "schema", "data.bars"],
        capture_output=True,
        env=env,
        check=True,
    )
    assert json.loads(schema.stdout) == tasks.schema("data.bars")
    code = """
import json,sys,logging,pandas as pd
from omnifinan import tasks
from importlib.util import find_spec
before=(logging.getLoggerClass(),sys.excepthook)
frame=pd.DataFrame(dict(session_date=['2025-01-01','2025-01-02'],equity=[1.,1.2],
                         bench_equity=[1.,1.1],drawdown=[0.,0.]))
try:
    svg=tasks.render_plot(frame,kind='performance',format='svg').decode()
except ImportError:
    assert find_spec('pyomnix') is None
    svg=None
assert before==(logging.getLoggerClass(),sys.excepthook)
assert not {'matplotlib','pyomnix'}.intersection(sys.modules)
print(json.dumps(dict(svg=svg)))
"""
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, env=env, check=True)
    svg = json.loads(result.stdout)["svg"]
    if find_spec("pyomnix") is not None:
        assert ElementTree.fromstring(svg).tag.endswith("}svg")
    else:
        assert svg is None
