"""Legacy observation formats and derived series."""

import warnings
from datetime import date, datetime
from typing import Any

import pandas as pd

from .common import logger

RETIRED_MACRO_SERIES_KEYS = {
    "china_cpi_yoy",
    "china_industrial_production_yoy",
    "china_imports_yoy",
}


def _infer_date_and_value_columns(df: pd.DataFrame) -> tuple[str | None, str | None]:
    """Infer date and numeric value columns for noisy macro datasets."""
    if df is None or df.empty:
        return None, None
    date_col = None
    value_col = None
    best_date_count = -1
    best_value_count = -1

    sample = df.head(300)
    for col in sample.columns:
        s = sample[col]
        if pd.api.types.is_datetime64_any_dtype(s):
            date_count = int(s.notna().sum())
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                parsed_dates = pd.to_datetime(s, errors="coerce")
            date_count = int(parsed_dates.notna().sum())
        if date_count > best_date_count:
            best_date_count = date_count
            date_col = col

        if pd.api.types.is_numeric_dtype(s):
            value_count = int(s.notna().sum())
        else:
            parsed_numbers = pd.to_numeric(s, errors="coerce")
            value_count = int(parsed_numbers.notna().sum())
        if value_count > best_value_count:
            best_value_count = value_count
            value_col = col

    if best_date_count <= 0:
        date_col = None
    if best_value_count <= 0:
        value_col = None
    return date_col, value_col


def _normalize_macro_series(
    df: pd.DataFrame,
    *,
    series_name: str,
    source: str,
    start_date: str | None = None,
    end_date: str | None = None,
    date_col: str | None = None,
    value_col: str | None = None,
) -> dict[str, Any]:
    """Normalize raw macro dataframe into a stable date-value series payload."""
    if df is None or df.empty:
        return {
            "series": series_name,
            "source": source,
            "observations": [],
            "latest": None,
            "previous": None,
            "trend": "flat",
            "error": "empty dataframe",
            "fetched_at": datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
        }

    local_date_col = None
    local_value_col = None
    if date_col is None or value_col is None:
        local_date_col, local_value_col = _infer_date_and_value_columns(df)
    use_date_col = date_col or local_date_col
    use_value_col = value_col or local_value_col
    if use_date_col is None or use_value_col is None:
        return {
            "series": series_name,
            "source": source,
            "observations": [],
            "latest": None,
            "previous": None,
            "trend": "flat",
            "error": "could not infer date/value columns",
            "fetched_at": datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
        }

    work = df[[use_date_col, use_value_col]].copy()
    work.columns = ["date", "value"]
    work["date"] = _coerce_macro_date_series(work["date"])
    work["value"] = pd.to_numeric(work["value"], errors="coerce")
    work = work.dropna(subset=["date", "value"]).sort_values("date")
    full_work = work.copy()

    if start_date:
        start_dt = pd.to_datetime(start_date, errors="coerce")
        if pd.notna(start_dt):
            work = work[work["date"] >= start_dt]
    if end_date:
        end_dt = pd.to_datetime(end_date, errors="coerce")
        if pd.notna(end_dt):
            work = work[work["date"] <= end_dt]

    if work.empty and not full_work.empty:
        # Keep data continuity for low-frequency series even when caller window is narrow.
        work = full_work.tail(24).copy()

    observations = [
        {"date": ts.strftime("%Y-%m-%d"), "value": float(val)}
        for ts, val in zip(work["date"], work["value"], strict=False)
    ]
    latest = observations[-1] if observations else None
    previous = observations[-2] if len(observations) > 1 else None
    trend = "flat"
    if latest and previous:
        if latest["value"] > previous["value"]:
            trend = "up"
        elif latest["value"] < previous["value"]:
            trend = "down"

    payload = {
        "series": series_name,
        "source": source,
        "observations": observations,
        "latest": latest,
        "previous": previous,
        "trend": trend,
        "error": None,
        "fetched_at": datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
    }
    if observations and (start_date or end_date) and full_work.shape[0] > work.shape[0]:
        payload["note"] = "window_filtered_or_fallback_latest_used"
    return payload


MACRO_SOURCE_POLICY_VERSION = "fixed_sources_with_dbnomics_proxies"


def _coerce_macro_date_series(s: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(s):
        return pd.to_datetime(s, errors="coerce")
    raw = s.astype(str).str.strip()
    out = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")

    # 1) YYYYMMDD
    m = raw.str.fullmatch(r"\d{8}")
    if m.any():
        out.loc[m] = pd.to_datetime(raw.loc[m], format="%Y%m%d", errors="coerce")

    # 2) YYYYMM
    m = raw.str.fullmatch(r"\d{6}")
    if m.any():
        out.loc[m] = pd.to_datetime(raw.loc[m] + "01", format="%Y%m%d", errors="coerce")

    # 3) YYYY-MM / YYYY/MM
    m = raw.str.fullmatch(r"\d{4}[-/]\d{1,2}")
    if m.any():
        norm = raw.loc[m].str.replace("/", "-", regex=False) + "-01"
        out.loc[m] = pd.to_datetime(norm, format="%Y-%m-%d", errors="coerce")

    # 4) YYYY年MM月份 / YYYY年MM月
    m = raw.str.fullmatch(r"\d{4}年\d{1,2}(月份|月)")
    if m.any():
        norm = (
            raw.loc[m]
            .str.replace("年份", "年", regex=False)
            .str.replace("月份", "月", regex=False)
            .str.replace("年", "-", regex=False)
            .str.replace("月", "-01", regex=False)
        )
        out.loc[m] = pd.to_datetime(norm, format="%Y-%m-%d", errors="coerce")

    # 5) YYYY年M-N月 -> use N month
    m = raw.str.fullmatch(r"\d{4}年\d{1,2}-\d{1,2}月")
    if m.any():
        extracted = raw.loc[m].str.extract(r"(?P<y>\d{4})年(?P<m1>\d{1,2})-(?P<m2>\d{1,2})月")
        norm = extracted["y"] + "-" + extracted["m2"].str.zfill(2) + "-01"
        out.loc[m] = pd.to_datetime(norm, format="%Y-%m-%d", errors="coerce")

    # 6) fallback parser without warning spam
    rest = out.isna()
    if rest.any():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            out.loc[rest] = pd.to_datetime(raw.loc[rest], errors="coerce")
    return out


def _macro_error_payload(series_name: str, source: str, error: str) -> dict[str, Any]:
    return {
        "series": series_name,
        "source": source,
        "observations": [],
        "latest": None,
        "previous": None,
        "trend": "flat",
        "error": error,
        "fetched_at": datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
    }


def _payload_has_observations(payload: dict[str, Any] | None) -> bool:
    if not isinstance(payload, dict):
        return False
    obs = payload.get("observations", [])
    return isinstance(obs, list) and len(obs) > 0 and payload.get("error") is None


def _fixed_unavailable_payload(series_name: str, *, reason: str) -> dict[str, Any]:
    return _macro_error_payload(
        series_name,
        "fixed_sources_unavailable",
        f"unavailable in current fixed providers: {reason}",
    )


def _disable_if_ancient(
    payload: dict[str, Any] | None,
    *,
    series_name: str,
    max_age_days: int,
) -> dict[str, Any]:
    """Guardrail: if upstream delivers very stale data, mark series as fixed-unavailable.

    This prevents endless 'stale -> refresh' loops caused by broken upstream providers.
    """

    dt = _payload_latest_date(payload)
    if dt is None:
        return payload if isinstance(payload, dict) else _fixed_unavailable_payload(series_name, reason="missing latest_date")
    age_days = (date.today() - dt).days
    if age_days > max_age_days:
        logger.error(
            "Macro series %s upstream appears stale (age_days=%d > %d); marking fixed-unavailable.",
            series_name,
            age_days,
            max_age_days,
        )
        return _fixed_unavailable_payload(series_name, reason=f"upstream stale (latest_date={dt.isoformat()})")
    return payload if isinstance(payload, dict) else _fixed_unavailable_payload(series_name, reason="invalid payload")


def _first_non_empty_payload(candidates: list[dict[str, Any]]) -> dict[str, Any]:
    for payload in candidates:
        if _payload_has_observations(payload):
            return payload
    return candidates[0] if candidates else _macro_error_payload("unknown", "unknown", "no payload candidates")


def _payload_latest_date(payload: dict[str, Any] | None) -> date | None:
    if not isinstance(payload, dict):
        return None
    latest = payload.get("latest")
    if isinstance(latest, dict):
        d = latest.get("date")
        if isinstance(d, str):
            for fmt in ("%Y-%m-%d", "%Y%m%d"):
                try:
                    return datetime.strptime(d[:10], fmt).date()
                except Exception:
                    continue
    return None


def _derived_growth_from_level_payload(
    base_payload: dict[str, Any],
    *,
    series_name: str,
    periods: int,
    source: str,
    annualize: bool = False,
) -> dict[str, Any]:
    obs = base_payload.get("observations", []) if isinstance(base_payload, dict) else []
    if not isinstance(obs, list) or not obs:
        return _macro_error_payload(series_name, source, "base observations unavailable")
    rows = []
    for row in obs:
        if not isinstance(row, dict):
            continue
        d = row.get("date")
        v = row.get("value")
        if d is None or v is None:
            continue
        rows.append({"date": d, "value": v})
    df = pd.DataFrame(rows)
    if df.empty:
        return _macro_error_payload(series_name, source, "base observations unavailable")
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df = df.dropna(subset=["date", "value"]).sort_values("date")
    pct = df["value"].pct_change(periods=periods)
    if annualize:
        pct = ((1.0 + pct) ** 4) - 1.0
    df["value"] = pct * 100.0
    df = df.dropna(subset=["value"])
    if df.empty:
        return _macro_error_payload(series_name, source, "insufficient history for growth calculation")
    df["date"] = df["date"].dt.strftime("%Y-%m-%d")
    return _normalize_macro_series(
        df[["date", "value"]],
        series_name=series_name,
        source=source,
        date_col="date",
        value_col="value",
    )


def _clone_series_payload(base_payload: dict[str, Any], *, series_name: str, source: str) -> dict[str, Any]:
    if not isinstance(base_payload, dict):
        return _macro_error_payload(series_name, source, "base payload unavailable")
    cloned = dict(base_payload)
    cloned["series"] = series_name
    cloned["source"] = source
    return cloned


def _rebase_index_payload(
    base_payload: dict[str, Any],
    *,
    series_name: str,
    source: str,
    baseline: float = 100.0,
) -> dict[str, Any]:
    if not isinstance(base_payload, dict):
        return _macro_error_payload(series_name, source, "base payload unavailable")
    obs = base_payload.get("observations", [])
    if not isinstance(obs, list) or not obs:
        return _macro_error_payload(series_name, source, "base observations unavailable")
    rows: list[dict[str, Any]] = []
    for row in obs:
        if not isinstance(row, dict):
            continue
        d = row.get("date")
        v = row.get("value")
        if d is None or v is None:
            continue
        try:
            rows.append({"date": d, "value": float(v) - baseline})
        except Exception:
            continue
    if not rows:
        return _macro_error_payload(series_name, source, "base observations unavailable")
    df = pd.DataFrame(rows)
    return _normalize_macro_series(
        df[["date", "value"]],
        series_name=series_name,
        source=source,
        date_col="date",
        value_col="value",
    )
