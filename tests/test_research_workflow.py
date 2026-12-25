"""Offline public workflow with the actual exchange calendar and disk cache."""

import json

import numpy as np
import pandas as pd

from omnifinan import catalog, data, research
from omnifinan.data.providers import us_market


def test_bars_to_indicator_validation_and_agent_preview(monkeypatch, tmp_path):
    tickers = ["AAPL", "MSFT", "JPM", "BAC"]
    calls = []

    def history(symbol, query):
        calls.append(symbol)
        days = us_market.schedule(query.start, query.end).index.tz_localize("America/New_York")
        t = np.arange(len(days))
        phase = tickers.index(symbol)
        close = 100 + t * (phase + 1) / 10 + np.sin(t + phase)
        return pd.DataFrame(
            {"Open": close, "High": close + 1, "Low": close - 1, "Close": close, "Volume": 500 + t},
            index=days,
        )

    monkeypatch.setattr(us_market, "_history", history)

    def query():
        return data.bars(
            [f"US:STOCK:{symbol}" for symbol in tickers],
            source="yahoo",
            start="2024-04-01",
            end="2024-06-01",
            price_basis="split_adjusted",
            cache=tmp_path,
        ).require_complete()

    fresh = query()
    cached = query()
    assert calls == tickers
    assert catalog.summarize(cached, limit=0)["complete"]
    assert len(cached.frame) == 44 * len(tickers)
    pd.testing.assert_series_equal(cached.frame["close"], fresh.frame["close"])

    features = research.technical_indicators(cached.frame, window=10, period=5)
    report = catalog.summarize(features, limit=0)["tables"]["frame"]
    assert report["diagnostics"]["warmup"]["rsi"] == 5 * len(tickers)
    assert report["preview"] == []
    split = pd.Timestamp("2024-05-01")
    study = research.validate_factor(features, score_col="rsi", split_date=split, execution_lag=2)
    assert (study.targets.execution_date > study.targets.session_date).all()
    assert study.targets.execution_date.min() == pd.Timestamp("2024-04-09")
    assert study.labels.loc[study.labels["sample"] == "in_sample", "label_end"].max() < split
    assert (
        study.labels.loc[study.labels["sample"] == "out_of_sample", "session_date"].min() == split
    )

    preview = json.loads(json.dumps(catalog.summarize(study, limit=2), allow_nan=False))
    assert [row["sample"] for row in preview["tables"]["summary"]["preview"]] == [
        "in_sample",
        "out_of_sample",
    ]
    assert preview["tables"]["daily"]["truncated"]
    assert preview["tables"]["labels"]["rows"] == len(study.labels)
