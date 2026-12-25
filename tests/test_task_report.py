import re
from html import escape
from xml.etree import ElementTree

import numpy as np
import pandas as pd
import pytest

from omnifinan import catalog, data, research
from omnifinan.tasks import TaskResult, render_html

_CHART = dict(step="study", table="frame", x="when", y="value")


def _task(raw, *, limit=1):
    summary = catalog.summarize(raw, limit=limit)
    source = isinstance(raw, data.DataResult)
    step = {
        "call": "data.bars" if source else "research.returns",
        "params": {"window": 10},
        "inputs": {},
        "sources": ["study"] if source else [],
        "summary": summary,
        "quality": [],
    }
    report = {
        "version": 1,
        "library_version": "0.2",
        "steps": {"study": step},
        "sources": {"study": catalog._source(raw)} if source else {},
    }
    return TaskResult(results={"study": raw}, report=report)


def _svg(html):
    return ElementTree.fromstring(re.search(r"<svg.*?</svg>", html).group())


def _points(line):
    return [tuple(map(float, point.split(","))) for point in line.get("points").split()]


def test_report_escapes_text_and_includes_quality_lineage_and_bounded_preview():
    unsafe = '</title><script>alert("unsafe")</script><img src="elsewhere">'
    frame = pd.DataFrame(
        {"when": ["2024-01-01", "2024-01-02"], "value": [1, 2], unsafe: [unsafe, "hidden"]}
    )
    raw = data.DataResult(
        frame,
        {"source": "yahoo", "note": unsafe},
        {"A": {"complete": False, "missing_count": 1}},
        [{"reason": unsafe}],
    )
    task = _task(raw)
    step = task.report["steps"]["study"]
    step["quality"] = [{"table": "frame", "code": "gap", "count": 1, "reason": unsafe}]
    step.update(reused_from="first", inputs={"bars": unsafe}, params={"unsafe": unsafe})
    html = render_html(task, title=unsafe, charts=[dict(_CHART, title=unsafe)])
    assert "Content-Security-Policy" in html and "@media print" in html
    assert "<script" not in html and "<img" not in html and "<link" not in html
    assert escape(unsafe) in html and "hidden" not in html
    assert _svg(html).findtext("title") == unsafe
    assert "1 of 2 rows shown · 3 fields · truncated" in html
    assert "Quality · gap" in html and "Reused from" in html and "first" in html
    assert "Params" in html and "Inputs" in html
    assert "Incomplete" in html and "missing_count" in html and "yahoo" in html
    assert html.index("Incomplete source") < html.index("<figure>") < html.index("<table>")
    assert task.report["sources"]["study"]["sha256"] in html


def test_chart_sorts_full_series_preserves_time_distances_and_breaks_at_gaps():
    frame = pd.DataFrame(
        {
            "when": [f"2024-01-{day:02}" for day in [11, 3, 8, 2, 1, 9, 10]],
            "value": [90.0, np.nan, 70.0, 20.0, 10.0, np.inf, 80.0],
        }
    )
    before = frame.copy()
    task = _task(frame, limit=0)
    html = render_html(task, charts=[_CHART])
    assert html == render_html(task, charts=[_CHART])
    assert "0 of 7 rows shown" in html and "2 missing or non-finite" in html
    svg = _svg(html)
    first, last = map(_points, svg.findall("polyline"))
    assert (len(first), len(last)) == (2, 2)
    assert first[0][1] > first[1][1] > last[-1][1]
    width = last[-1][0] - first[0][0]
    assert first[1][0] - first[0][0] == pytest.approx(width / 10)
    assert float(svg.find("circle").get("cx")) - first[0][0] == pytest.approx(width * 0.7)
    labels = [node.text for node in svg.findall("text")]
    assert labels[-2:] == ["2024-01-01", "2024-01-11"]
    assert "10" in labels and "90" in labels
    pd.testing.assert_frame_equal(frame, before)


def test_named_index_and_flat_dataclass_series_have_honest_labels():
    index = pd.date_range("2024-01-01 10:00", periods=2, freq="h", tz="Asia/Singapore")
    daily = pd.DataFrame({"equity": [1.0, 1.0]}, index=index.rename("session_date"))
    empty = pd.DataFrame()
    study = research.ValidationResult(empty, daily, empty, empty)
    task = _task(study)
    chart = dict(step="study", table="daily", x="session_date", y="equity")
    svg = _svg(render_html(task, charts=(chart,)))
    a, b = _points(svg.find("polyline"))
    assert a[1] == b[1]
    assert [node.text for node in svg.findall("text")] == [
        "1",
        "2024-01-01 02:00:00",
        "2024-01-01 03:00:00",
    ]
    plain = render_html(task)
    assert "<svg" not in plain and "session_date" in plain


def test_wide_preview_preserves_all_fields_and_nearby_y_ticks_remain_distinct():
    frame = pd.DataFrame(
        {
            "when": ["2024-01-01", "2024-01-02"],
            "value": [1.0000001, 1.0000002],
            **{f"field_{i}": [f"first_{i}", f"later_{i}"] for i in range(10)},
        }
    )
    html = render_html(_task(frame), charts=[_CHART])
    assert "field_9" in html and "first_9" in html and "later_9" not in html
    labels = [node.text for node in _svg(html).findall("text")]
    assert labels[0] == "1.0000001" and labels[-3] == "1.0000002"


@pytest.mark.parametrize(
    "invalid",
    [
        {},
        dict(_CHART, title=" "),
        dict(_CHART, step="missing"),
        dict(_CHART, table="__dict__"),
        dict(_CHART, x="unknown"),
        dict(_CHART, y="unknown"),
        dict(_CHART, html="<b>"),
    ],
)
def test_invalid_chart_requests_fail(invalid):
    frame = pd.DataFrame({"when": ["2024-01-01", "2024-01-02"], "value": [1, 2]})
    with pytest.raises(ValueError):
        render_html(_task(frame), charts=[invalid])


@pytest.mark.parametrize(
    "changes",
    [
        {"when": ["2024-01-01T00:00Z", "2023-12-31T19:00-05:00"]},
        {"when": ["2024-01-01", None]},
        {"when": [1, 2]},
        {"when": ["not a date", "2024-01-01"]},
        {"instrument_id": ["A", "B"]},
        {"value": [True, False]},
        {"value": ["high", "low"]},
        {"value": [1, np.nan]},
    ],
)
def test_bad_axes_and_mixed_series_are_rejected(changes):
    frame = pd.DataFrame({"when": ["2024-01-01", "2024-01-02"], "value": [1, 2]})
    with pytest.raises(ValueError):
        render_html(_task(frame.assign(**changes)), charts=[_CHART])


def test_ambiguous_index_field_is_rejected():
    frame = pd.DataFrame({"when": ["2024-01-01", "2024-01-02"], "value": [1, 2]})
    frame.index.name = "when"
    with pytest.raises(ValueError, match="one column"):
        render_html(_task(frame), charts=[_CHART])
