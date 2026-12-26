"""Offline, printable research reports. All report content is plain text."""

import json
from dataclasses import fields, is_dataclass
from html import escape
from itertools import batched

import numpy as np
import pandas as pd

from .plot import _dates, _prepare, _render
from .runner import TaskResult

_STYLE = """
*{box-sizing:border-box}
body{margin:0;background:#edf1f0;color:#172f39;font:15px/1.55 system-ui,sans-serif}
main{max-width:1050px;margin:auto;background:white;padding:4% 5%;overflow-wrap:anywhere}
header{border-top:5px solid #126c62;border-bottom:1px solid #b3c9c7;padding:20px 0}
h1{font:normal clamp(28px,4vw,46px)/1.1 Georgia,serif;margin:14px 0}
h2{font-size:21px;margin:0 0 6px}h3{font-size:16px;margin:18px 0 6px}
small,p{color:#51656c;font-size:13px;font-weight:400;margin:5px 0}
b{color:#11685f;font-size:12px;letter-spacing:1px}
section{padding:24px 0;border-bottom:1px solid #cedbdb}
code{font:12px/1.5 ui-monospace,Consolas,monospace;color:#233f4e}
aside{margin:10px 0;padding:6px 12px;border-left:3px solid #ad5e16;background:#fff7e8}
aside strong{color:#87430d}
table{width:100%;border-collapse:collapse;margin-bottom:12px;table-layout:fixed;
font-size:12px;font-variant-numeric:tabular-nums}
th,td{text-align:left;vertical-align:top;padding:7px;border-bottom:1px solid #e2e9e9}
th{background:#ecf4f2;color:#245852;font-weight:600}
th:first-child{width:3em}tbody tr:nth-child(even){background:#f8faf9}
figure{margin:18px 0;padding:12px;border:1px solid #cfdfdd;border-radius:6px}
figcaption{font-weight:650}svg{width:100%;display:block}
svg text{font:11px ui-monospace,Consolas,monospace;fill:#455e66}
footer{margin-top:18px;font-size:12px;color:#50666b}
@media screen and (max-width:660px){.scroll{overflow-x:auto}table{min-width:620px}}
@page{size:A4;margin:14mm}
@media print{
body,main{background:white;padding:0;margin:0;font-size:10pt}
h1{font-size:24pt}h2{font-size:15pt}th,td,code{font-size:8pt}
h2,h3,figcaption{break-after:avoid}tr,figure,aside{break-inside:avoid}
}
"""
_CHART_FIELDS = {"step", "table", "x", "y"}
_MIN_POINTS = 2


def _text(value) -> str:
    if not isinstance(value, str):
        value = json.dumps(value, ensure_ascii=False, allow_nan=False)
    return escape(str(value))


def _line(label, value) -> str:
    return f"<p>{label} &nbsp; <code>{_text(value)}</code></p>"


def _cell(value) -> str:
    if isinstance(value, float):
        return f'<td title="{_text(value)}">{value:.8g}</td>'
    return f"<td>{_text(value)}</td>"


def _quality(issue) -> str:
    notes = {k: v for k, v in issue.items() if k not in ("code", "table", "count")}
    detail = _line("Details", notes) if notes else ""
    return (
        f"<aside><strong>Quality · {_text(issue['code'])}</strong>"
        f" &nbsp; {_text(issue['table'])} · count {_text(issue['count'])}{detail}</aside>"
    )


def _preview(name, table) -> str:
    rows = table["preview"]
    columns = table["index_columns"] + table["columns"]
    status = " · truncated" if table["truncated"] else ""
    html = [
        f"<h3>{_text(name)} &nbsp; <small>{len(rows)} of {table['rows']:,} rows shown"
        f" · {len(columns)} fields{status}</small></h3>"
    ]
    if not rows:
        html.append(_line("Fields", columns))
    # Keep wide frames legible on paper without silently dropping fields.
    for group in batched(columns, 6) if rows else ():
        labels = "".join(f"<th>{_text(key)}</th>" for key in group)
        html.append(f'<div class="scroll"><table><thead><tr><th>#</th>{labels}</tr></thead><tbody>')
        for i, row in enumerate(rows, 1):
            cells = "".join(_cell(row[key]) for key in group)
            html.append(f"<tr><td>{i}</td>{cells}</tr>")
        html.append("</tbody></table></div>")
    for key in ("missing", "nonfinite", "diagnostics"):
        if table[key]:
            html.append(_line(key.capitalize(), table[key]))
    return "".join(html)


def _series(frame, x, y):
    if not frame.columns.is_unique or x == y or y not in frame:
        raise ValueError("Expected distinct chart fields and an existing y column")
    index = _dates(frame, x)
    if "instrument_id" in frame and frame["instrument_id"].nunique(dropna=False) > 1:
        raise ValueError("Chart requires a single instrument")
    if frame[y].dtype.kind not in "iuf":
        raise ValueError("Chart y must be a numeric column")
    order = index.argsort()
    values = frame[y].to_numpy(dtype=float, na_value=np.nan)[order]
    if np.isfinite(values).sum() < _MIN_POINTS:
        raise ValueError("Chart requires at least two finite y observations")
    return index[order], values


def _svg(times, values, title) -> str:
    valid = np.flatnonzero(np.isfinite(values))
    low, high = float(values[valid].min()), float(values[valid].max())
    span = high - low
    if not np.isfinite(span):
        raise ValueError("Chart y range exceeds floating-point limits")

    def height(v):
        return 112 if not span else 204 - 184 * ((v - low) / span)

    parts = [f'<svg viewBox="0 0 805 245" role="img"><title>{_text(title)}</title>']
    ticks = sorted({low, low + span / 2, high})
    labels = [f"{v:.6g}" for v in ticks]
    if len(set(labels)) != len(labels):
        labels = [repr(v) for v in ticks]
    left, right = max(58, max(map(len, labels)) * 7 + 14), 785
    xs = left + (right - left) * ((times - times[0]) / (times[-1] - times[0]))
    for tick, label in zip(ticks, labels, strict=True):
        y = height(tick)
        parts.append(
            f'<path d="M{left} {y:.2f}H{right}" stroke="#d5e1df"/>'
            f'<text x="{left - 9}" y="{y + 4:.2f}" text-anchor="end">{label}</text>'
        )
    for pos, stamp, anchor in ((left, times[0], "start"), (right, times[-1], "end")):
        label = stamp.date().isoformat() if stamp == stamp.normalize() else stamp.isoformat(" ")
        parts.append(f'<text x="{pos}" y="230" text-anchor="{anchor}">{label}</text>')
    for run in np.split(valid, np.flatnonzero(np.diff(valid) > 1) + 1):
        if len(run) == 1:
            i = run[0]
            parts.append(
                f'<circle cx="{xs[i]:.2f}" cy="{height(values[i]):.2f}" r="3" fill="#096e62"/>'
            )
        else:
            points = " ".join(f"{xs[i]:.2f},{height(values[i]):.2f}" for i in run)
            parts.append(
                f'<polyline points="{points}" fill="none" stroke="#096e62" stroke-width="2.3"/>'
            )
    return "".join(parts) + "</svg>"


def _table(result, step, table):
    if step not in result.results or step not in result.report["steps"]:
        raise ValueError("Unknown chart step")
    if table not in result.report["steps"][step]["summary"]["tables"]:
        raise ValueError("Unknown chart table")
    raw = result.results[step]
    if isinstance(raw, pd.DataFrame) and table == "frame":
        frame = raw
    elif is_dataclass(raw) and table in {f.name for f in fields(raw)}:
        frame = getattr(raw, table)
    else:
        raise ValueError("Unknown chart table")
    if not isinstance(frame, pd.DataFrame):
        raise ValueError("Chart table must be a DataFrame")
    return frame


def _chart(result, spec):
    if (
        not isinstance(spec, dict)
        or not _CHART_FIELDS <= spec.keys() <= _CHART_FIELDS | {"title"}
        or not all(isinstance(v, str) and v.strip() for v in spec.values())
    ):
        raise ValueError("Each chart needs step, table, x, y and an optional title")
    step, table, x, y = (spec[key] for key in ("step", "table", "x", "y"))
    frame = _table(result, step, table)
    times, values = _series(frame, x, y)
    title = spec.get("title", y)
    gaps = int((~np.isfinite(values)).sum())
    return (
        f"<figure><figcaption>{_text(title)}</figcaption>"
        f"<p>{_text(step)} / {_text(table)} · {_text(x)} (UTC) · {_text(y)} · {len(values):,} rows"
        f" · {gaps:,} missing or non-finite</p>{_svg(times, values, title)}</figure>"
    )


def _charts(result, charts):
    figures, plots = [], {}
    for i, spec in enumerate(charts):
        if not isinstance(spec, dict) or "kind" not in spec:
            figures.append(_chart(result, spec))
            continue
        if not {"step", "table", "kind"} <= spec.keys() <= {
            "step",
            "table",
            "kind",
            "title",
            "instruments",
            "sample",
        } or not all(isinstance(spec[k], str) and spec[k].strip() for k in ("step", "table")):
            raise ValueError("Financial charts need step, table, kind and valid plot options")
        options = spec.copy()
        frame = _table(result, options.pop("step"), options.pop("table"))
        plots[i] = _prepare(frame, **options)
        figures.append("")
    if plots:
        images = _render(list(plots.values()), "png")
        for i, image in zip(plots, images, strict=True):
            title = _text(plots[i]["title"])
            spec = charts[i]
            figures[i] = (
                f"<figure><figcaption>{title}</figcaption>"
                f"<p>{_text(spec['step'])} / {_text(spec['table'])} · {_text(spec['kind'])}</p>"
                f'<img style="width:100%" alt="{title}" src="data:image/png;base64,{image}">'
                "</figure>"
            )
    return figures, bool(plots)


def render_html(result: TaskResult, *, title="OmniFinan Research", charts=()) -> str:
    """Return a self-contained printable HTML document without writing files.

    Table previews use the task report. Each chart reads the full original table.
    Pass a list or tuple of dictionaries with step, table, x, y and optional title.
    Use table="frame" for a DataFrame or DataResult. x must be a unique ISO date
    or timestamp column or named index. Times are sorted and normalized to UTC,
    treating naive times as UTC. y must have at least two finite numeric values.
    Missing and infinite values break the line. Absent dates are not inferred.
    For optional financial PNGs replace x and y with kind and render_plot
    options (except format). Both styles may appear in the same report.
    """
    if not isinstance(result, TaskResult):
        raise TypeError("result must be a TaskResult")
    if not isinstance(title, str) or not title.strip():
        raise ValueError("Expected a nonempty report title")
    if not isinstance(charts, (list, tuple)):
        raise TypeError("charts must be a list or tuple")
    report = result.report
    steps, sources = report["steps"], report["sources"]
    figures, embedded = _charts(result, charts)
    images = "img-src data:; " if embedded else ""
    parts = [
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        '<meta http-equiv="Content-Security-Policy" content="default-src \'none\'; '
        f"{images}style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'\">"
        f"<title>{_text(title)}</title><style>{_STYLE}</style></head><body><main>"
        f"<header><b>OMNIFINAN &nbsp; / &nbsp; {_text(report['library_version'])}</b>"
        f"<h1>{_text(title)}</h1><p>Steps {len(steps)} · Sources {len(sources)}"
        f" · Charts {len(charts)}</p></header>"
    ]
    for key, source in sources.items():
        if not source["complete"]:
            parts.append(
                f"<aside>Incomplete source · {_text(key)}. Check coverage and issues below.</aside>"
            )
    parts.extend(figures)
    for i, (key, step) in enumerate(steps.items(), 1):
        parts.append(
            f"<section><b>{i:02} &nbsp; / &nbsp; {_text(step['call'])}</b><h2>{_text(key)}</h2>"
        )
        for field in ("reused_from", "sources", "inputs", "params"):
            if step.get(field):
                parts.append(_line(field.replace("_", " ").capitalize(), step[field]))
        parts.extend(_quality(issue) for issue in step["quality"])
        parts.extend(_preview(k, t) for k, t in step["summary"]["tables"].items())
        parts.append("</section>")
    if sources:
        parts.append("<section><h2>Source evidence</h2>")
        for key, source in sources.items():
            state = "Complete" if source["complete"] else "Incomplete"
            parts.append(f"<h3>{_text(key)} · {state} · {source['rows']:,} rows</h3>")
            for field in (
                "meta",
                "coverage",
                "issues",
                "fetched_at_min",
                "fetched_at_max",
                "sha256",
            ):
                parts.append(_line(field, source[field]))
        parts.append("</section>")
    parts.append(
        f"<footer>OmniFinan · Report format {_text(report['version'])}</footer>"
        "</main></body></html>"
    )
    return "".join(parts)
