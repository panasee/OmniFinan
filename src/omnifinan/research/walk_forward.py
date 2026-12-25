"""Rolling, flat-to-flat evaluation of an explicit set of factor rules."""

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from numbers import Real

import numpy as np
import pandas as pd

from .validation import _LABEL, _check_lag, _daily_panel, _execution_returns, _factor_targets

_MIN_SESSIONS = 2
_DEFAULTS = {"quantile": 0.2, "min_universe": 2, "long_short": False}


@dataclass(frozen=True)
class WalkForwardResult:
    """Comparisons for all rules and the requested out-of-sample path."""

    summary: pd.DataFrame
    trials: pd.DataFrame
    daily: pd.DataFrame
    targets: pd.DataFrame


def _rules(candidates):
    if not isinstance(candidates, Mapping) or not candidates:
        raise ValueError("Provide named candidate rules")
    seen = set()
    for name, config in candidates.items():
        if not isinstance(name, str) or not name.strip() or not isinstance(config, Mapping):
            raise ValueError("Each candidate needs a name and a parameter mapping")
        rule = {**_DEFAULTS, **config}
        if rule.keys() != {*_DEFAULTS, "score_col"}:
            raise ValueError(f"Expected score_col and optional {list(_DEFAULTS)} for {name}")
        if not isinstance(rule["score_col"], str) or not rule["score_col"].strip():
            raise ValueError("score_col must be a column name")
        if _LABEL.search(rule["score_col"]):
            raise ValueError("A forward label cannot be a signal")
        if not isinstance(rule["long_short"], bool):
            raise ValueError("long_short must be a boolean")
        if isinstance(rule["quantile"], bool) or not isinstance(rule["quantile"], Real):
            raise ValueError("quantile must be a fraction")
        if isinstance(rule["min_universe"], bool) or not isinstance(
            rule["min_universe"], (int, np.integer)
        ):
            raise ValueError("min_universe must be an integer")
        key = tuple(rule.values())
        if key in seen:
            raise ValueError(f"Duplicate candidate parameters for {name}")
        seen.add(key)
        yield name, rule


def _block(panel, targets, dates, cost_rate, name):
    # A fill on the last close would have no subsequent return. Exit there instead.
    fills = targets.loc[(targets.execution_date >= dates[0]) & (targets.execution_date < dates[-1])]
    if fills.empty:
        raise ValueError(f"No executable {name} target in {dates[0].date()} to {dates[-1].date()}")
    window = panel.loc[panel.session_date.between(dates[0], dates[-1])]
    path = _execution_returns(window, fills, cost_rate, liquidate=True)
    return path, fills


def _metrics(path):
    return {
        "return": path.equity.iloc[-1] - 1,
        "mean_daily_net": path.net_ret.mean(),
        "max_drawdown": path.drawdown.min(),
        "turnover": path.turnover.sum(),
        "cost_sum": path.cost.sum(),
    }


def _check_holdout(holdout):
    if not isinstance(holdout, (tuple, list)):
        raise ValueError("holdout requires [start, end) dates")
    try:
        start, end = (date.fromisoformat(value) for value in holdout)
    except (TypeError, ValueError):
        raise ValueError("holdout dates must use YYYY-MM-DD") from None
    if [start.isoformat(), end.isoformat()] != list(holdout):
        raise ValueError("holdout dates must use YYYY-MM-DD")
    if start >= end:
        raise ValueError("holdout start must precede its exclusive end")
    return pd.Timestamp(start), pd.Timestamp(end)


def _sessions(count):
    if isinstance(count, bool) or not isinstance(count, (int, np.integer)) or count < _MIN_SESSIONS:
        raise ValueError("Training and test lengths must each span at least two sessions")
    return int(count)


def _windows(sessions, first, lag, counts, holdout):
    gap = lag - 2
    if holdout is not None:
        if any(count is not None for count in counts):
            raise ValueError("Do not combine holdout with train_sessions or test_sessions")
        start, end = _check_holdout(holdout)
        if end > sessions[-1] + pd.Timedelta(days=1):
            raise ValueError("Supply bars through the holdout end or a later session")
        left, right = map(int, sessions.searchsorted([start, end]))
        if right - left < _MIN_SESSIONS or left - gap - first < _MIN_SESSIONS:
            raise ValueError("Insufficient training or holdout history for two sessions each")
        return [(sessions[first : left - gap], sessions[left:right])], len(sessions) - right

    train, test = map(_sessions, counts)
    start = first + train + gap
    folds, unused = divmod(len(sessions) - start, test)
    if folds < 1:
        raise ValueError("Insufficient history for a full training and test block")
    windows = []
    for i in range(folds):
        left = start + i * test
        stop = left - gap
        windows.append((sessions[stop - train : stop], sessions[left : left + test]))
    return windows, unused


def _fold(panel, strategies, window, cost_rate, path_candidate):
    train, test = window
    rows = []
    for name, (settings, targets) in strategies.items():
        path, _ = _block(panel, targets, train, cost_rate, name)
        stats = {f"train_{key}": value for key, value in _metrics(path).items()}
        rows.append({"candidate": name, **settings, **stats})
    scores = pd.DataFrame(rows).set_index("candidate")
    winner = scores.train_return.idxmax()
    tracked = winner if path_candidate is None else path_candidate
    scores["train_rank"] = scores.train_return.rank(ascending=False, method="min").astype(int)

    tests = {}
    for name, (_, targets) in strategies.items():
        path, fills = _block(panel, targets, test, cost_rate, name)
        tests[name] = _metrics(path)
        if name == tracked:
            selected = path
            orders = fills
    trials = scores.join(pd.DataFrame.from_dict(tests, orient="index").add_prefix("test_"))
    trials["selected"] = trials.index == winner
    trials["test_rank"] = trials.test_return.rank(ascending=False, method="min").astype(int)
    trials["test_vs_median"] = trials.test_return - trials.test_return.median()
    trials["daily_gap"] = trials.test_mean_daily_net - trials.train_mean_daily_net
    trials["benchmark_return"] = selected.bench_equity.iloc[-1] - 1
    trials["train_start"], trials["train_end"] = train[0], train[-1]
    trials["test_start"], trials["test_end"] = test[0], test[-1]
    return (
        trials.reset_index(),
        selected.assign(candidate=tracked),
        orders.assign(candidate=tracked),
    )


def _summarize_trials(trials, unused):
    rows = []
    for name, group in [*trials.groupby("candidate"), (None, trials.loc[trials.selected])]:
        rows.append(
            {
                "selection": "fixed" if name is not None else "train_winner",
                "candidate": name,
                "folds": len(group),
                "times_selected": group.selected.sum(),
                "mean_train_daily_net": group.train_mean_daily_net.mean(),
                "mean_test_daily_net": group.test_mean_daily_net.mean(),
                "mean_daily_gap": group.daily_gap.mean(),
                "test_return": (1 + group.test_return).prod() - 1,
                "benchmark_return": (1 + group.benchmark_return).prod() - 1,
                "median_test_return": group.test_return.median(),
                "worst_test_return": group.test_return.min(),
                "test_below_median_count": (group.test_vs_median < 0).sum(),
                "test_win_count": (group.test_return > group.benchmark_return).sum(),
                "unused_sessions": unused,
            }
        )
    return pd.DataFrame(rows)


def walk_forward(
    bars: pd.DataFrame,
    candidates: Mapping[str, Mapping[str, str | float | bool]],
    *,
    train_sessions: int | None = None,
    test_sessions: int | None = None,
    holdout: tuple[str, str] | None = None,
    path_candidate: str | None = None,
    execution_lag: int = 2,
    cost_rate: float = 0.001,
) -> WalkForwardResult:
    """Compare all rules in rolling test blocks or one date-bounded holdout.

    Supply complete aligned daily bars and named settings such as
    {"fast": {"score_col": "ret_5", "quantile": 0.25}}. Optional min_universe
    and long_short default to 2 and False. Quantile defaults to 0.2. Scores must
    be known at their close. Warm-up history may precede each training block.

    Supply train_sessions and test_sessions for rolling windows, or holdout
    as (start, end) ISO dates for a single [start, end) session-date window.
    The latter trains from the first common executable close through the
    signal date for the first test close. Each block needs at least two closes.
    Supply complete bars through end minus one calendar day or a later session.
    Verify actual test_start and test_end in trials. unused_sessions counts
    supplied closes after the test. Gaps common to all inputs are undetectable.

    Count closes including entry and exit. Start the first training window at
    the first common executable close. Select the highest compounded net training
    return, breaking ties by candidate name. The earliest test signal is at
    train_end, filling execution_lag - 1 closes later, with returns from the
    next close. Shift both windows by test_sessions. Only full test blocks count.

    Each block starts flat and exits at its last close. Both trades incur costs.
    There is no exposure between blocks. Missing targets leave weights unchanged
    within a block. Every rule needs an executable target per block. Benchmark
    returns use the cost-free daily equal-weight universe over the same closes.

    trials.selected always identifies the training winner. daily and targets
    track that winner by default. Set path_candidate to a declared name to
    track it across blocks without changing trials or summary. The mechanical
    final exit appears in turnover only. Choose the rule before seeing returns.
    daily_gap is test minus train mean daily net return. A training winner
    below the test median signals weak transfer, not an overfitting probability.
    Reserve a separate holdout if these comparisons influence future choices.
    """
    execution_lag = _check_lag(execution_lag)
    if path_candidate is not None and (
        not isinstance(path_candidate, str)
        or not isinstance(candidates, Mapping)
        or path_candidate not in candidates
    ):
        raise ValueError("path_candidate must name a declared candidate")
    if (
        isinstance(cost_rate, bool)
        or not isinstance(cost_rate, Real)
        or not np.isfinite(cost_rate)
        or cost_rate < 0
    ):
        raise ValueError("cost_rate must be finite and nonnegative")
    panel = _daily_panel(bars, 1)
    if panel.price_basis.isin(["mark", "index"]).any():
        raise ValueError("Reference prices cannot serve as execution prices")
    sessions = pd.DatetimeIndex(panel.session_date.unique())
    common = sessions
    strategies = {}
    for name, settings in sorted(_rules(candidates)):
        col = settings["score_col"]
        if col not in panel or panel[col].dtype.kind not in "iuf":
            raise ValueError(f"Expected a real numeric score: {col}")
        targets = _factor_targets(panel, settings, execution_lag)
        strategies[name] = (settings, targets)
        common = common.intersection(targets.execution_date)
    if common.empty:
        raise ValueError("No common executable close for the supplied rules")
    windows, unused = _windows(
        sessions,
        sessions.get_loc(common[0]),
        execution_lag,
        (train_sessions, test_sessions),
        holdout,
    )
    trials, daily, orders = [], [], []
    for i, window in enumerate(windows):
        stats, path, fills = _fold(panel, strategies, window, cost_rate, path_candidate)
        trials.append(stats.assign(fold=i + 1))
        daily.append(path.assign(fold=i + 1))
        orders.append(fills.assign(fold=i + 1))
    comparisons = pd.concat(trials, ignore_index=True)
    path = pd.concat(daily)
    path["equity"] = (1 + path.net_ret).cumprod()
    path["drawdown"] = path.equity / path.equity.cummax().clip(lower=1) - 1
    path["bench_equity"] = (1 + path.bench_ret).cumprod()
    return WalkForwardResult(
        _summarize_trials(comparisons, unused),
        comparisons,
        path,
        pd.concat(orders, ignore_index=True),
    )
