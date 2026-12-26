"""Alpaca transport fixtures use New York's Thanksgiving week and winter close."""

import pandas as pd
import pytest

from omnifinan import data
from omnifinan.data.providers import us_minutes as sip

SYMBOLS = ["US:ETF:SPY", "US:ETF:QQQ"]
DAYS = dict(start="2024-11-27", end="2024-11-30")
ARGS = dict(source="alpaca", interval="1m")
FRIDAY = dict(start="2024-11-29", end="2024-11-30")


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setenv("APCA_API_KEY_ID", "fixture")
    monkeypatch.setenv("APCA_API_SECRET_KEY", "fixture-secret")
    monkeypatch.setattr(sip, "_get", lambda *a: pytest.fail("Unexpected network request"))


def make_rows(start, count):
    return [
        dict(t=t.isoformat().replace("+00:00", "Z"), o=10, h=11, l=9, c=10, v=25)
        for t in pd.date_range(start, periods=count, freq="min")
    ]


def test_incremental_batch_and_refresh(monkeypatch, tmp_path):
    calls = []

    def request(feed, url, params, headers):
        assert url.endswith("/stocks/bars") and params["symbols"] == "SPY,QQQ"
        assert params["feed"] == "sip"
        calls.append(params)
        daysize = 210 if params["start"].startswith("2024-11-29") else 390
        rows = make_rows(params["start"], daysize)
        if params.get("page_token"):
            return {"bars": {"QQQ": rows}}
        return {"bars": {"SPY": rows}, "next_page_token": "next"}

    monkeypatch.setattr(sip, "_get", request)

    def get(**kw):
        return data.bars(SYMBOLS, **ARGS, workers=2, cache=tmp_path, **kw).require_complete()

    get(start=DAYS["start"], end=FRIDAY["start"])
    result = get(**DAYS)
    assert result.frame.instrument_id.unique().tolist() == SYMBOLS
    assert len(result.frame) == 1200
    assert calls[2]["start"] == "2024-11-29T14:30:00+00:00"
    assert len(calls) == 4
    for info in result.coverage.values():
        assert info["cache"] == dict(status="extended", reused_rows=390, fetched_rows=210)
    get(**FRIDAY, refresh=True)
    cached = get(**DAYS, cache_only=True)
    assert len(calls) == 6 and len(cached.frame) == 1200
    assert not data.plan_bars(SYMBOLS, cache=tmp_path, **DAYS, **ARGS)["network_subjects"]


def test_partial_missing_symbol_does_not_poison_cache(monkeypatch, tmp_path):
    def request(*args):
        return {"bars": {"SPY": make_rows("2024-11-29T14:30Z", 210)}}

    monkeypatch.setattr(sip, "_get", request)
    r = data.bars(SYMBOLS, **ARGS, **FRIDAY, cache=tmp_path, allow_partial=True)
    assert r.coverage[SYMBOLS[1]]["missing_count"] == 210
    assert r.frame.instrument_id.unique().tolist() == SYMBOLS[:1]
    assert (
        data.plan_bars(SYMBOLS, cache=tmp_path, **ARGS, **FRIDAY)["network_subjects"] == SYMBOLS[1:]
    )
    with pytest.raises(data.CacheMiss):
        data.bars(SYMBOLS, cache=tmp_path, cache_only=True, **ARGS, **FRIDAY)


def test_cached_middle_day_is_not_downloaded_again(monkeypatch, tmp_path):
    calls = []

    def request(feed, url, params, headers):
        calls.append((params["start"][:10], params["end"][:10]))
        return dict(symbol="SPY", bars=make_rows(params["start"], 390))

    monkeypatch.setattr(sip, "_get", request)
    data.bars(SYMBOLS[0], cache=tmp_path, start="2024-11-26", end="2024-11-27", **ARGS)
    frame = data.bars(
        SYMBOLS[0], cache=tmp_path, start="2024-11-25", end="2024-11-28", **ARGS
    ).frame
    assert len(frame) == 1170 and frame.bar_start.is_monotonic_increasing
    assert calls == [(day, day) for day in ("2024-11-26", "2024-11-25", "2024-11-27")]


@pytest.mark.parametrize(
    "session,start,count", [("pre", "2024-11-29T09:00Z", 330), ("post", "2024-11-29T18:00Z", 420)]
)
def test_extended_sessions(monkeypatch, tmp_path, session, start, count):
    rows = make_rows(start, count)
    monkeypatch.setattr(sip, "_get", lambda *a: dict(symbol="SPY", bars=rows))
    kw = dict(**ARGS, **FRIDAY, cache=tmp_path, session=session)
    data.bars(SYMBOLS[0], **kw)
    r = data.bars(SYMBOLS[0], **kw, cache_only=True).frame
    assert len(r) == count and r.session_date.eq("2024-11-29").all()
    assert r.bar_start.iloc[0] == pd.Timestamp(start)
    assert r.bar_end.iloc[-1] == pd.Timestamp(start) + pd.Timedelta(minutes=count)
    with pytest.raises(data.CacheMiss):
        data.bars(SYMBOLS[0], **ARGS, **FRIDAY, cache=tmp_path, cache_only=True)
    rows.pop()
    with pytest.raises(data.IncompleteData):
        data.bars(SYMBOLS[0], **kw, refresh=True)
    assert len(data.bars(SYMBOLS[0], **kw, cache_only=True).frame) == count


def test_sip_prints_preserve_conditions_and_precision(monkeypatch):
    base = dict(
        t="2024-11-29T14:30:59.999999999Z", p=100, s=30, i=1, x="D", z="C", c=["@", "7", "V"]
    )
    calls = []

    def request(feed, url, params, headers):
        assert url.endswith("/SPY/trades")
        assert params["end"].replace("+00:00", "Z") == base["t"]
        calls.append(params)
        if params.get("page_token"):
            return dict(
                symbol="SPY", trades=[dict(base, i=2, c=["@"]), dict(base, i=3, c=["@", "?"])]
            )
        return dict(symbol="SPY", trades=[base], next_page_token="next")

    monkeypatch.setattr(sip, "_get", request)
    dates = dict(start="2024-11-29T14:30Z", end="2024-11-29T14:31Z")
    f = data.trades(SYMBOLS[0], **dates).require_complete().frame
    assert len(calls) == 2 and f["size"].sum() == 90
    assert f.is_contingent.tolist() == [True, False, False]
    assert f.condition_labels.tolist() == ["qualified_contingent|contingent", "regular", "other"]
    assert f.conditions.iloc[0] == "@|7|V"
    base["s"] = 0
    with pytest.raises(data.DataError, match="Invalid SIP"):
        data.trades(SYMBOLS[0], **dates)
    with pytest.raises(ValueError, match="timezone-aware"):
        data.trades(SYMBOLS[0], **DAYS)


def test_failed_batch_no_retries(monkeypatch):
    calls = []

    def denied(*args):
        calls.append(args)
        raise data.DataError("HTTP 403")

    monkeypatch.setattr(sip, "_get", denied)
    with pytest.raises(data.IncompleteData) as info:
        data.bars(SYMBOLS, **ARGS, **DAYS, allow_partial=True)
    assert len(calls) == 1
    assert [issue["subject"] for issue in info.value.issues] == SYMBOLS
