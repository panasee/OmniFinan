"""Readers for the legacy fixed-source macro catalog."""

import json
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from datetime import date
from io import StringIO
from typing import Any, Literal

import akshare as ak
import pandas as pd
import requests
from pyomnix.consts import OMNIX_PATH

from .common import logger
from .macro_series import _macro_error_payload, _normalize_macro_series, _payload_has_observations


def _get_fred_api_key() -> str | None:
    try:
        from ..data.providers.credentials import get_api_key, load_provider_credentials

        cfg_key = get_api_key("fred")
        if cfg_key:
            return cfg_key

        payload = load_provider_credentials()
        if isinstance(payload, dict):
            for key_name in ("fred_api_key", "FRED_API_KEY"):
                raw = payload.get(key_name)
                if isinstance(raw, str) and raw.strip():
                    return raw.strip()
            node = payload.get("fred")
            if isinstance(node, dict):
                raw = node.get("key")
                if isinstance(raw, str) and raw.strip():
                    return raw.strip()
    except Exception:
        return None
    return None


def _fred_fetch_series(
    *,
    series_name: str,
    series_id: str,
    start_date: str | None = None,
    end_date: str | None = None,
    transform: str | None = None,
) -> dict[str, Any]:
    source = f"fred:{series_id}"
    params: dict[str, Any] = {"series_id": series_id, "file_type": "json"}
    api_key = _get_fred_api_key()
    if api_key:
        params["api_key"] = api_key
    # For yoy transforms we need ≥12 months of prior data for the shift(12) calculation.
    # Push observation_start back 13 months so the caller's start_date window has valid yoy values.
    fetch_start = start_date
    if transform == "yoy" and start_date:
        try:
            _sd = pd.to_datetime(start_date)
            fetch_start = (_sd - pd.DateOffset(months=13)).strftime("%Y-%m-%d")
        except Exception:
            pass
    if fetch_start:
        params["observation_start"] = fetch_start
    if end_date:
        params["observation_end"] = end_date
    def _finalize(df: pd.DataFrame) -> dict[str, Any]:
        if df.empty:
            return _macro_error_payload(series_name, source, "empty FRED response")
        if transform == "yoy":
            df["date"] = pd.to_datetime(df["date"], errors="coerce")
            df = df.dropna(subset=["date"]).sort_values("date")
            df["value"] = (df["value"] / df["value"].shift(12) - 1.0) * 100.0
            df = df.dropna(subset=["value"])
            df["date"] = df["date"].dt.strftime("%Y-%m-%d")
        return _normalize_macro_series(
            df,
            series_name=series_name,
            source=source,
            start_date=start_date,
            end_date=end_date,
            date_col="date",
            value_col="value",
        )

    # Primary: FRED JSON API
    try:
        resp = requests.get(
            "https://api.stlouisfed.org/fred/series/observations",
            params=params,
            timeout=20,
        )
        resp.raise_for_status()
        payload = resp.json()
        rows = payload.get("observations", [])
        clean_rows: list[dict[str, Any]] = []
        for row in rows:
            raw_value = row.get("value")
            if raw_value in (None, ".", ""):
                continue
            try:
                clean_rows.append({"date": str(row.get("date")), "value": float(raw_value)})
            except (TypeError, ValueError):
                continue
        return _finalize(pd.DataFrame(clean_rows))
    except Exception as exc:
        logger.warning("FRED JSON fetch failed for %s(%s): %s", series_name, series_id, exc)

    # Fallback: official FRED graph CSV endpoint (works in environments where JSON API rejects requests).
    try:
        csv_params: dict[str, Any] = {"id": series_id}
        if fetch_start:
            csv_params["cosd"] = fetch_start
        if end_date:
            csv_params["coed"] = end_date
        resp_csv = requests.get(
            "https://fred.stlouisfed.org/graph/fredgraph.csv",
            params=csv_params,
            timeout=20,
        )
        resp_csv.raise_for_status()
        df = pd.read_csv(
            StringIO(resp_csv.text),
            dtype=str,
        )
        if df.empty or "DATE" not in df.columns:
            return _macro_error_payload(series_name, source, "unexpected FRED CSV response")
        value_col = next((c for c in df.columns if c != "DATE"), None)
        if value_col is None:
            return _macro_error_payload(series_name, source, "FRED CSV missing value column")
        df = df.rename(columns={"DATE": "date", value_col: "value"})
        df["value"] = pd.to_numeric(df["value"], errors="coerce")
        df = df.dropna(subset=["value"])
        return _finalize(df[["date", "value"]].copy())
    except Exception as exc:
        logger.warning("FRED CSV fallback failed for %s(%s): %s", series_name, series_id, exc)
        return _macro_error_payload(series_name, source, str(exc))


def _yfinance_fetch_series(
    *,
    series_name: str,
    ticker: str,
    start_date: str | None = None,
    end_date: str | None = None,
) -> dict[str, Any]:
    """Fetch a daily close series from Yahoo Finance and normalize to macro series payload.

    This is intended for market-price series (FX/futures/indices) where FRED may have
    publication lags.
    """

    source = f"yfinance:{ticker}"
    try:
        from ..data.providers.yahoo_adapter import get_default_yahoo_adapter

        df = get_default_yahoo_adapter().download_history(
            ticker,
            start_date=start_date,
            end_date=end_date,
            interval="1d",
            auto_adjust=False,
            threads=False,
        )
    except Exception as exc:
        return _macro_error_payload(series_name, source, f"yfinance adapter failed: {exc}")

    if df is None or df.empty:
        return _macro_error_payload(series_name, source, "empty yfinance response")

    if "Close" not in df.columns:
        return _macro_error_payload(series_name, source, "yfinance missing Close column")

    work = df[["Close"]].copy()
    work = work.rename(columns={"Close": "value"})
    work = work.reset_index().rename(columns={"Date": "date", "Datetime": "date"})

    if "date" not in work.columns:
        return _macro_error_payload(series_name, source, "yfinance missing date column")

    work["date"] = pd.to_datetime(work["date"], errors="coerce")
    work["value"] = pd.to_numeric(work["value"], errors="coerce")
    work = work.dropna(subset=["date", "value"]).sort_values("date")
    work["date"] = work["date"].dt.strftime("%Y-%m-%d")

    return _normalize_macro_series(
        work[["date", "value"]],
        series_name=series_name,
        source=source,
        start_date=start_date,
        end_date=end_date,
        date_col="date",
        value_col="value",
    )


def _world_bank_fetch_series(
    *,
    series_name: str,
    indicator: str,
    country: str = "USA",
    start_date: str | None = None,
    end_date: str | None = None,
) -> dict[str, Any]:
    source = f"world_bank:{country}:{indicator}"
    try:
        resp = requests.get(
            f"https://api.worldbank.org/v2/country/{country}/indicator/{indicator}",
            params={"format": "json", "per_page": 20000},
            timeout=20,
        )
        resp.raise_for_status()
        payload = resp.json()
        if not isinstance(payload, list) or len(payload) < 2 or not isinstance(payload[1], list):
            return _macro_error_payload(series_name, source, "unexpected World Bank response")
        rows = payload[1]
        parsed: list[dict[str, Any]] = []
        for row in rows:
            year = row.get("date")
            value = row.get("value")
            if year in (None, "") or value in (None, ""):
                continue
            try:
                parsed.append({"date": f"{int(year):04d}-12-31", "value": float(value)})
            except (TypeError, ValueError):
                continue
        df = pd.DataFrame(parsed)
        if df.empty:
            return _macro_error_payload(series_name, source, "empty World Bank response")
        return _normalize_macro_series(
            df,
            series_name=series_name,
            source=source,
            start_date=start_date,
            end_date=end_date,
            date_col="date",
            value_col="value",
        )
    except Exception as exc:
        logger.warning("World Bank fetch failed for %s(%s): %s", series_name, indicator, exc)
        return _macro_error_payload(series_name, source, str(exc))


def _imf_fetch_series(
    *,
    series_name: str,
    indicator: str,
    country: str = "USA",
    start_date: str | None = None,
    end_date: str | None = None,
) -> dict[str, Any]:
    source = f"imf_datamapper:{indicator}:{country}"
    try:
        resp = requests.get(
            f"https://www.imf.org/external/datamapper/api/v1/{indicator}/{country}",
            timeout=20,
        )
        resp.raise_for_status()
        payload = resp.json()
        values = payload.get("values", {})
        indicator_map = values.get(indicator, {})
        country_map = indicator_map.get(country, {})
        parsed: list[dict[str, Any]] = []
        for year, value in country_map.items():
            if value in (None, ""):
                continue
            try:
                parsed.append({"date": f"{int(year):04d}-12-31", "value": float(value)})
            except (TypeError, ValueError):
                continue
        df = pd.DataFrame(parsed)
        if df.empty:
            return _macro_error_payload(series_name, source, "empty IMF response")
        return _normalize_macro_series(
            df,
            series_name=series_name,
            source=source,
            start_date=start_date,
            end_date=end_date,
            date_col="date",
            value_col="value",
        )
    except Exception as exc:
        logger.warning("IMF fetch failed for %s(%s): %s", series_name, indicator, exc)
        return _macro_error_payload(series_name, source, str(exc))


def _dbnomics_fetch_series(
    *,
    series_name: str,
    provider_code: str,
    dataset_code: str,
    series_code: str,
    start_date: str | None = None,
    end_date: str | None = None,
) -> dict[str, Any]:
    """Fetch one DBnomics series and normalize to macro payload.

    DBnomics API returns `period`/`value` vectors (not an `observations` list) for many providers.
    We convert period strings to YYYY-MM-DD with best-effort rules.
    """

    source = f"dbnomics:{provider_code}/{dataset_code}/{series_code}"
    try:
        url = f"https://api.db.nomics.world/v22/series/{provider_code}/{dataset_code}/{series_code}"
        resp = requests.get(url, params={"observations": "true", "metadata": "false"}, timeout=30)
        resp.raise_for_status()
        payload = resp.json()
        docs = payload.get("series", {}).get("docs", [])
        if not docs:
            return _macro_error_payload(series_name, source, "empty DBnomics response")
        doc = docs[0]
        periods = doc.get("period", [])
        values = doc.get("value", [])
        if not isinstance(periods, list) or not isinstance(values, list) or len(periods) != len(values):
            return _macro_error_payload(series_name, source, "invalid DBnomics period/value vectors")

        parsed: list[dict[str, Any]] = []
        for p, v in zip(periods, values):
            if v in (None, "", "NA"):
                continue
            try:
                fv = float(v)
            except Exception:
                continue

            ps = str(p)
            if len(ps) == 4 and ps.isdigit():
                ds = f"{ps}-12-31"
            elif len(ps) == 7 and ps[4] == "-":
                ds = f"{ps}-01"
            else:
                ds = ps
            parsed.append({"date": ds, "value": fv})

        df = pd.DataFrame(parsed)
        if df.empty:
            return _macro_error_payload(series_name, source, "empty DBnomics series")

        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df["value"] = pd.to_numeric(df["value"], errors="coerce")
        df = df.dropna(subset=["date", "value"]).sort_values("date")
        df["date"] = df["date"].dt.strftime("%Y-%m-%d")

        return _normalize_macro_series(
            df[["date", "value"]],
            series_name=series_name,
            source=source,
            start_date=start_date,
            end_date=end_date,
            date_col="date",
            value_col="value",
        )
    except Exception as exc:
        logger.warning("DBnomics fetch failed for %s: %s", series_name, exc)
        return _macro_error_payload(series_name, source, str(exc))


def _akshare_fetch_series(
    *,
    series_name: str,
    fetcher_name: str,
    source: str,
    start_date: str | None = None,
    end_date: str | None = None,
    date_col: str | None = None,
    value_col: str | None = None,
) -> dict[str, Any]:
    fetcher = getattr(ak, fetcher_name, None)
    if fetcher is None:
        return _macro_error_payload(series_name, source, f"akshare fetcher unavailable: {fetcher_name}")
    try:
        with ThreadPoolExecutor(max_workers=1) as ex:
            fut = ex.submit(fetcher)
            df = fut.result(timeout=300)
        if series_name == "china_urban_unemployment" and {"item", "value", "date"}.issubset(set(df.columns)):
            mask = df["item"].astype(str).str.contains("全国城镇调查失业率", na=False)
            if mask.any():
                df = df.loc[mask, ["date", "value"]].copy()
        use_date_col = date_col
        use_value_col = value_col
        if series_name == "china_shibor_3m":
            use_date_col = next(
                (col for col in df.columns if str(col).upper() in {"DATE", "日期", "TRADE_DATE"}),
                None,
            )
            use_value_col = next((col for col in df.columns if "3M" in str(col).upper()), None)
        return _normalize_macro_series(
            df,
            series_name=series_name,
            source=source,
            start_date=start_date,
            end_date=end_date,
            date_col=use_date_col,
            value_col=use_value_col,
        )
    except FuturesTimeoutError:
        logger.warning("AkShare macro fetch timed out for %s via %s", series_name, fetcher_name)
        return _macro_error_payload(series_name, source, "timeout")
    except Exception as exc:
        logger.warning("AkShare macro fetch failed for %s via %s: %s", series_name, fetcher_name, exc)
        return _macro_error_payload(series_name, source, str(exc))


def _mas_fetch_sg_10y_yield(
    *,
    series_name: str,
    start_date: str | None = None,
    end_date: str | None = None,
) -> dict[str, Any]:
    source = "mas:sgs_original_maturity_10y"
    try:
        resp = requests.get(
            "https://eservices.mas.gov.sg/statistics/fdanet/BondOriginalMaturities.aspx?type=NX",
            timeout=30,
        )
        resp.raise_for_status()
        tables = pd.read_html(StringIO(resp.text))
        if not tables:
            return _macro_error_payload(series_name, source, "empty MAS table")
        df = tables[0]
        # Flatten two-level headers (Yield/Price columns per issue).
        if isinstance(df.columns, pd.MultiIndex):
            flat_cols = []
            for lv0, lv1 in df.columns:
                a = str(lv0).strip()
                b = str(lv1).strip()
                flat_cols.append(f"{a}|{b}" if b and b.lower() != "nan" else a)
            df.columns = flat_cols
        else:
            df.columns = [str(c).strip() for c in df.columns]

        date_col = next((c for c in df.columns if "Issue Code" in c), None)
        if date_col is None:
            date_col = df.columns[0]
        yield_cols = [c for c in df.columns if str(c).strip().endswith("|Yield") or str(c).strip() == "Yield"]
        if not yield_cols:
            yield_cols = [c for c in df.columns if "Yield" in str(c)]
        if not yield_cols:
            return _macro_error_payload(series_name, source, "MAS 10Y page missing yield columns")

        work = pd.DataFrame()
        work["date"] = pd.to_datetime(df[date_col], errors="coerce", dayfirst=True)
        ymat = df[yield_cols].apply(pd.to_numeric, errors="coerce")
        work["value"] = ymat.mean(axis=1, skipna=True)
        work = work.dropna(subset=["date", "value"]).sort_values("date")
        if work.empty:
            return _macro_error_payload(series_name, source, "MAS 10Y page parsed empty")
        work["date"] = work["date"].dt.strftime("%Y-%m-%d")
        return _normalize_macro_series(
            work[["date", "value"]],
            series_name=series_name,
            source=source,
            start_date=start_date,
            end_date=end_date,
            date_col="date",
            value_col="value",
        )
    except Exception as exc:
        logger.warning("MAS SG 10Y fetch failed for %s: %s", series_name, exc)
        return _macro_error_payload(series_name, source, str(exc))


def _parse_ism_month_label(label: str, *, index_hint: int) -> str | None:
    raw = str(label).strip()
    if not raw:
        return None
    parsed = pd.to_datetime(raw, errors="coerce")
    if pd.notna(parsed):
        return parsed.strftime("%Y-%m-%d")
    # Fallback for labels like "January"/"Jan" without explicit year.
    months = {
        "jan": 1,
        "feb": 2,
        "mar": 3,
        "apr": 4,
        "may": 5,
        "jun": 6,
        "jul": 7,
        "aug": 8,
        "sep": 9,
        "oct": 10,
        "nov": 11,
        "dec": 12,
    }
    token = raw[:3].lower()
    month = months.get(token)
    if month is None:
        return None
    # Infer year by walking backwards from current month for 12M history tables.
    today = date.today()
    year = today.year
    if month > today.month:
        year -= 1
    # index_hint handles same-month labels in older rows.
    year -= index_hint // 12
    return f"{year:04d}-{month:02d}-01"


def _extract_ism_table_rows(df: pd.DataFrame) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if df is None or df.empty:
        return rows

    work = df.copy()
    work.columns = [str(c).strip() for c in work.columns]
    lc_cols = [c.lower() for c in work.columns]

    # Long format: has a month/date column and a PMI column.
    pmi_col = next((c for c in work.columns if "pmi" in c.lower()), None)
    date_col = next((c for c in work.columns if any(k in c.lower() for k in ("month", "date"))), None)
    if pmi_col and date_col:
        for i, row in work.iterrows():
            raw_value = pd.to_numeric(row.get(pmi_col), errors="coerce")
            if pd.isna(raw_value):
                continue
            d = _parse_ism_month_label(str(row.get(date_col)), index_hint=int(i))
            if d is None:
                continue
            rows.append({"date": d, "value": float(raw_value)})
        return rows

    # Wide format: first column is row label, one row named PMI and month columns in header.
    if work.shape[1] >= 3 and not any("pmi" in c for c in lc_cols):
        label_col = work.columns[0]
        pmi_row = None
        for _, row in work.iterrows():
            label = str(row.get(label_col, "")).lower()
            if "pmi" in label:
                pmi_row = row
                break
        if pmi_row is not None:
            month_cols = work.columns[1:]
            for i, col in enumerate(month_cols):
                raw_value = pd.to_numeric(pmi_row.get(col), errors="coerce")
                if pd.isna(raw_value):
                    continue
                d = _parse_ism_month_label(str(col), index_hint=i)
                if d is None:
                    continue
                rows.append({"date": d, "value": float(raw_value)})
            return rows
    return rows


def _ism_fetch_series(
    *,
    series_name: str,
    report_type: Literal["manufacturing", "services"],
    start_date: str | None = None,
    end_date: str | None = None,
) -> dict[str, Any]:
    source = f"ism_public:{report_type}"
    month_names = [
        "january",
        "february",
        "march",
        "april",
        "may",
        "june",
        "july",
        "august",
        "september",
        "october",
        "november",
        "december",
    ]
    today = date.today()
    idx = today.month - 1
    prev_idx = (idx - 1) % 12
    base = (
        "https://www.ismworld.org/supply-management-news-and-reports/reports/ism-pmi-reports/pmi/"
        if report_type == "manufacturing"
        else "https://www.ismworld.org/supply-management-news-and-reports/reports/ism-pmi-reports/services/"
    )
    urls = [f"{base}{month_names[idx]}/", f"{base}{month_names[prev_idx]}/"]
    try:
        tables = []
        last_exc: Exception | None = None
        for url in urls:
            try:
                resp = requests.get(
                    url,
                    headers={
                        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
                    },
                    timeout=25,
                )
                resp.raise_for_status()
                tables = pd.read_html(StringIO(resp.text))
                if tables:
                    break
            except Exception as exc:
                last_exc = exc
                continue
        if not tables:
            if last_exc:
                return _macro_error_payload(series_name, source, str(last_exc))
            return _macro_error_payload(series_name, source, "ISM table not found")
        parsed_rows: list[dict[str, Any]] = []
        for table in tables:
            parsed_rows.extend(_extract_ism_table_rows(table))
        if not parsed_rows:
            return _macro_error_payload(series_name, source, "ISM PMI rows not parsed")
        df = pd.DataFrame(parsed_rows).drop_duplicates(subset=["date"]).sort_values("date")
        return _normalize_macro_series(
            df,
            series_name=series_name,
            source=source,
            start_date=start_date,
            end_date=end_date,
            date_col="date",
            value_col="value",
        )
    except Exception as exc:
        logger.warning("ISM fetch failed for %s(%s): %s", series_name, report_type, exc)
        return _macro_error_payload(series_name, source, str(exc))


def _load_us_pmi_local_series(
    *,
    series_name: str,
    bucket: Literal["service", "manufacturing"],
    start_date: str | None = None,
    end_date: str | None = None,
) -> dict[str, Any]:
    source = f"local:us_pmi_json:{bucket}"
    p = OMNIX_PATH / "omnifinan" / "datasets" / "macro_indicators_history" / "us_pmi.json"
    if not p.exists():
        return _macro_error_payload(series_name, source, f"missing file: {p}")
    try:
        payload = json.loads(p.read_text(encoding="utf-8"))
        rows = payload.get(bucket, []) if isinstance(payload, dict) else []
        if not isinstance(rows, list):
            return _macro_error_payload(series_name, source, f"invalid bucket type: {bucket}")
        parsed: list[dict[str, Any]] = []
        for row in rows:
            if not isinstance(row, dict):
                continue
            d = row.get("date")
            v = row.get("value")
            if d in (None, "") or v in (None, ""):
                continue
            try:
                parsed.append({"date": str(d), "value": float(v)})
            except (TypeError, ValueError):
                continue
        if not parsed:
            return _macro_error_payload(series_name, source, f"empty or invalid rows for {bucket}")
        df = pd.DataFrame(parsed).drop_duplicates(subset=["date"]).sort_values("date")
        return _normalize_macro_series(
            df,
            series_name=series_name,
            source=source,
            start_date=start_date,
            end_date=end_date,
            date_col="date",
            value_col="value",
        )
    except Exception as exc:
        return _macro_error_payload(series_name, source, str(exc))


def _load_us_pmi_series_with_fallback(
    *,
    series_name: str,
    ak_fetcher: str,
    local_bucket: Literal["service", "manufacturing"],
    start_date: str | None = None,
    end_date: str | None = None,
) -> dict[str, Any]:
    primary = _akshare_fetch_series(
        series_name=series_name,
        fetcher_name=ak_fetcher,
        source=f"akshare:us_macro:{ak_fetcher}",
        start_date=start_date,
        end_date=end_date,
        date_col="日期",
        value_col="今值",
    )
    if _payload_has_observations(primary):
        return primary
    fallback = _load_us_pmi_local_series(
        series_name=series_name,
        bucket=local_bucket,
        start_date=start_date,
        end_date=end_date,
    )
    if _payload_has_observations(fallback):
        return fallback
    return primary
