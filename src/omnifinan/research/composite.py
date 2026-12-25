"""Weighted daily signals with a common cross-section for all components."""

from collections.abc import Mapping
from math import isfinite
from numbers import Real

import numpy as np
import pandas as pd

from ..analysis.factor_mining import zscore_by_date
from .validation import _LABEL, _daily_panel

_MIN_MEMBERS = 2
_SPREAD_TOLERANCE = 1e-12


def _factor_weights(weights):
    if not isinstance(weights, Mapping) or not weights:
        raise ValueError("Supply a nonempty mapping of factor names to weights")
    for name, weight in weights.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Factor names must be nonempty strings")
        if _LABEL.search(name):
            raise ValueError(f"A forward label cannot be a factor: {name}")
        if (
            isinstance(weight, bool)
            or not isinstance(weight, Real)
            or not isfinite(weight)
            or weight == 0
        ):
            raise ValueError(f"Expected a finite nonzero real weight for {name}")
    vector = pd.Series(weights, dtype=float)
    scale = vector.abs().sum()
    if not isfinite(scale) or scale == 0:
        raise ValueError("Sum of absolute weights must be finite and positive")
    return vector / scale


def _factor_values(panel, names):
    if missing := set(names).difference(panel):
        raise ValueError(f"Unknown factors: {sorted(missing)}")
    for name in names:
        if panel[name].dtype.kind not in "iuf":
            raise ValueError(f"Expected a real numeric factor column: {name}")
    values = panel[names].astype(float)
    if np.isinf(values).any().any():
        raise ValueError("Factors must be finite or missing")
    return values


def _standardize(values, days, sector):
    missing = values.isna()
    names = values.columns.to_numpy()
    result = pd.DataFrame(index=values.index)
    result["composite_missing"] = [tuple(names[row]) for row in missing.to_numpy()]
    reason = pd.Series(index=values.index, dtype=object)
    complete = ~missing.any(axis=1)
    reason.loc[~complete] = "missing_factor"
    if sector is not None:
        result["composite_sector"] = sector
        size = complete.groupby([days, sector], observed=True).transform("sum")
        reason.loc[complete & size.lt(_MIN_MEMBERS)] = "insufficient_sector"

    eligible = reason.isna()
    count = eligible.groupby(days).transform("sum")
    result["composite_count"] = count
    reason.loc[eligible & count.lt(_MIN_MEMBERS)] = "insufficient_cross_section"
    # Mask whole rows before computing *any* means and sample standard deviations.
    sample = values.where(reason.isna()).assign(session_date=days)
    scored, columns = zscore_by_date(sample, values.columns, date_col="session_date")
    z = scored[columns]
    reason.loc[reason.isna() & z.isna().any(axis=1)] = "zero_variance"
    result["composite_reason"] = reason
    return result, z


def composite_factor(
    bars: pd.DataFrame,
    weights: Mapping[str, float],
    *,
    sectors: Mapping[str, str] | None = None,
) -> pd.DataFrame:
    """Combine daily cross-sectional z-scores and optionally remove sector means.

    Supply complete aligned daily bars, including high, low and volume, for
    a fixed universe chosen before evaluation. Use membership and sector
    information known at that time. Verify that external numeric columns
    were known by the signal close. Common forward-label names are rejected,
    but names cannot establish availability. Built-ins such as ret_5 and volatility_20
    are recomputed from bars using the same rules as validate_factor.

    Each nonzero signed weight is divided by the sum of all absolute weights.
    A session uses only instruments with every requested value present. If
    sectors is supplied, map exactly the input instruments to fixed labels.
    Sector groups with fewer than two complete members are removed before
    computing the shared cross-sectional sample mean and standard deviation
    (ddof=1). composite_count reports that sample size. Factor z-scores are
    appended as <name>_z. composite_raw is their weighted sum.

    composite_score equals the raw score without sectors. With sectors it is
    the raw score minus its equal-weight sector mean on that session. Scored
    sector groups therefore average zero. A portfolio selected by score need
    not have neutral holdings. A final score range of at most 1e-12 in a
    comparison group is treated as indistinguishable, including cancellation.

    Missing inputs (including warm-up) appear in composite_missing. Insufficient
    members, a constant factor or a flat score leave composite_score missing
    with a composite_reason. No row is dropped, filled or reweighted. Original
    columns, row order and index labels are preserved. Pass the returned table
    to validate_factor with score_col="composite_score".
    """
    vector = _factor_weights(weights)
    names = list(vector.index)
    if missing := {"session_date", "high", "low", "volume"}.difference(bars.columns):
        raise ValueError(f"Missing daily factor input columns: {sorted(missing)}")
    position = object()
    source = bars.reset_index(drop=True)
    source[position] = np.arange(len(source))
    panel = _daily_panel(source, 1)
    values = _factor_values(panel, names)
    days = panel["session_date"]
    sector = None
    if sectors is not None:
        if (
            not isinstance(sectors, Mapping)
            or set(sectors) != set(panel["instrument_id"])
            or any(not isinstance(label, str) or not label.strip() for label in sectors.values())
        ):
            raise ValueError("Map every instrument and only those instruments to nonempty sectors")
        sector = panel["instrument_id"].map(dict(sectors))

    result, z = _standardize(values, days, sector)
    result[z.columns] = z
    raw = pd.Series(z.to_numpy() @ vector.to_numpy(), index=panel.index)
    grouped = raw.groupby(days if sector is None else [days, sector], observed=True)
    spread = grouped.transform("max") - grouped.transform("min")
    flat = result["composite_reason"].isna() & spread.le(_SPREAD_TOLERANCE)
    result.loc[flat, "composite_reason"] = "no_dispersion"
    result["composite_raw"] = raw
    score = raw if sector is None else raw - grouped.transform("mean")
    result["composite_score"] = score.where(result.composite_reason.isna())

    if collisions := list(result.columns.intersection(bars.columns)):
        raise ValueError(f"Already present composite columns: {collisions}")
    # Restore input positions even with duplicate index labels or shuffled rows.
    result.index = panel[position].to_numpy()
    result = result.sort_index()
    result.index = bars.index
    return pd.concat([bars, result], axis=1)
