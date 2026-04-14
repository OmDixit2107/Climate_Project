"""Download and assemble real climate time series from public sources.

Sources (no API keys required for defaults):
  - NASA GISS: global surface temperature anomalies (GISTEMP v4)
  - NOAA GML: Mauna Loa CO₂ monthly means
  - Our World in Data: global mean sea level (Church & White / UHSLC blend)
  - Open-Meteo Historical API: monthly precipitation and humidity (ERA5-based
    reanalysis at a configurable grid point — documented as a spatial proxy, not a global areal mean)

IPCC assessment products and full ECMWF ERA5 gridded fields are not shipped as
single CSV endpoints; see README for optional manual integration.
"""

from __future__ import annotations

import io
import logging
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests

logger = logging.getLogger(__name__)

DEFAULT_URLS = {
    "gistemp": "https://data.giss.nasa.gov/gistemp/tabledata_v4/GLB.Ts+dSST.csv",
    "co2_mlo": "https://gml.noaa.gov/webdata/ccgg/trends/co2/co2_mm_mlo.csv",
    "sea_level_owid": "https://ourworldindata.org/grapher/sea-level-rise.csv",
}

OPEN_METEO_ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"


class RealDataFetchError(RuntimeError):
    """Raised when a required real dataset cannot be loaded (no synthetic fallback)."""


def _http_get_text(
    url: str,
    timeout: float,
    user_agent: str,
    retries: int = 2,
) -> str:
    headers = {"User-Agent": user_agent}
    last_err: Optional[Exception] = None
    for attempt in range(retries + 1):
        try:
            r = requests.get(url, timeout=timeout, headers=headers)
            r.raise_for_status()
            return r.text
        except Exception as e:
            last_err = e
            logger.warning("GET %s failed (attempt %s/%s): %s", url, attempt + 1, retries + 1, e)
            if attempt < retries:
                time.sleep(1.5 * (attempt + 1))
    raise RealDataFetchError(
        f"Failed to download required climate data after {retries + 1} attempts.\n"
        f"URL: {url}\n"
        f"Error: {last_err}\n"
        "Check your network connection, firewall, or try again later. "
        "Synthetic data is not used when use_real_api is true."
    ) from last_err


def parse_gistemp_monthly(
    csv_text: str,
    temp_baseline_c: float = 14.0,
) -> pd.DataFrame:
    """Parse NASA GISTEMP GLB.Ts+dSST wide CSV into monthly rows.

    Values are temperature anomalies (°C) relative to the GISTEMP baseline.
    We add ``temp_baseline_c`` so ``temperature`` is on an approximate absolute
    scale (°C) compatible with the rest of the pipeline.
    """
    lines = [ln.strip() for ln in csv_text.splitlines() if ln.strip()]
    if not lines:
        raise RealDataFetchError("GISTEMP response was empty.")

    header_idx = None
    for i, ln in enumerate(lines):
        if ("Year" in ln or "year" in ln) and "Jan" in ln and "," in ln:
            header_idx = i
            break
    if header_idx is None:
        raise RealDataFetchError("Could not find GISTEMP CSV header (expected Year,Jan,...).")

    buf = io.StringIO("\n".join(lines[header_idx:]))
    df = pd.read_csv(buf)
    year_col = "Year" if "Year" in df.columns else df.columns[0]
    month_names = [
        "Jan", "Feb", "Mar", "Apr", "May", "Jun",
        "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
    ]
    month_cols = [c for c in month_names if c in df.columns]
    if not month_cols:
        month_cols = [c for c in df.columns if str(c).strip()[:3] in month_names]
    if not month_cols:
        month_cols = [c for c in df.columns[1:13]]

    month_map = {
        "Jan": 1, "Feb": 2, "Mar": 3, "Apr": 4, "May": 5, "Jun": 6,
        "Jul": 7, "Aug": 8, "Sep": 9, "Oct": 10, "Nov": 11, "Dec": 12,
    }

    rows: List[Tuple[pd.Timestamp, float]] = []
    for _, row in df.iterrows():
        try:
            y = int(float(row[year_col]))
        except (TypeError, ValueError):
            continue
        for mc in month_cols:
            key = str(mc).strip()
            mi = month_map.get(key)
            if mi is None and len(key) >= 3:
                mi = month_map.get(key[:3])
            if mi is None:
                continue
            raw = row[mc]
            if pd.isna(raw):
                continue
            s = str(raw).strip()
            if not s or s.startswith("*"):
                continue
            try:
                anom = float(s)
            except ValueError:
                continue
            rows.append(
                (pd.Timestamp(year=y, month=mi, day=1), anom + temp_baseline_c)
            )

    if not rows:
        raise RealDataFetchError("No valid monthly temperature rows parsed from GISTEMP.")

    out = pd.DataFrame(rows, columns=["date", "temperature"]).drop_duplicates("date")
    out = out.set_index("date").sort_index()
    out = out[~out.index.duplicated(keep="last")]
    return out


def parse_co2_mlo_csv(csv_text: str) -> pd.DataFrame:
    """Parse NOAA GML Mauna Loa monthly CO₂ CSV."""
    buf = io.StringIO(csv_text)
    df = pd.read_csv(
        buf,
        comment="#",
        skipinitialspace=True,
    )
    df.columns = [c.strip() for c in df.columns]
    # Typical columns: year, month, average, deseasonalized, ...
    ycol = next((c for c in df.columns if c.lower() == "year"), None)
    mcol = next((c for c in df.columns if c.lower() == "month"), None)
    avg_col = next(
        (c for c in df.columns if "average" in c.lower() and "deseason" not in c.lower()),
        None,
    )
    if not ycol or not mcol:
        raise RealDataFetchError(f"Unexpected CO₂ CSV columns: {list(df.columns)}")
    if avg_col is None:
        numeric_cols = [c for c in df.columns if c not in (ycol, mcol)]
        avg_col = numeric_cols[0] if numeric_cols else None
    if avg_col is None:
        raise RealDataFetchError("Could not find CO₂ average column.")

    dates = []
    vals = []
    for _, row in df.iterrows():
        try:
            yi = int(row[ycol])
            mi = int(row[mcol])
            v = float(row[avg_col])
        except (TypeError, ValueError):
            continue
        if mi < 1 or mi > 12:
            continue
        dates.append(pd.Timestamp(year=yi, month=mi, day=1))
        vals.append(v)

    out = pd.DataFrame({"date": dates, "co2": vals}).drop_duplicates("date")
    out = out.set_index("date").sort_index()
    return out


def parse_owid_sea_level_csv(csv_text: str) -> pd.DataFrame:
    """Parse Our World in Data sea-level CSV (quarterly) to monthly by interpolation."""
    buf = io.StringIO(csv_text)
    df = pd.read_csv(buf)
    if "Day" not in df.columns:
        raise RealDataFetchError(f"Unexpected sea level CSV columns: {list(df.columns)}")
    # Use last numeric column as preferred combined series
    num_cols = [c for c in df.columns if c not in ("Entity", "Code", "Day")]
    if not num_cols:
        raise RealDataFetchError("No numeric sea level columns in OWID CSV.")
    value_col = num_cols[-1]
    df["date"] = pd.to_datetime(df["Day"], utc=True).dt.tz_localize(None).dt.to_period("M").dt.to_timestamp()
    s = df.groupby("date")[value_col].mean().sort_index()
    # Monthly grid via interpolation of quarterly / irregular series
    full_idx = pd.date_range(s.index.min(), s.index.max(), freq="MS")
    s = s.reindex(full_idx)
    s = s.interpolate(method="time")
    s = s.ffill().bfill()
    out = pd.DataFrame({"sea_level_mm": s.values}, index=s.index)
    return out


def _open_meteo_monthly_from_daily(
    latitude: float,
    longitude: float,
    start: pd.Timestamp,
    end: pd.Timestamp,
    daily_param: str,
    agg: str,
    timeout: float,
    user_agent: str,
    chunk_years: int = 4,
) -> pd.Series:
    """Aggregate Open-Meteo daily archive to monthly values.

    agg: 'sum' for precipitation (mm/month), 'mean' for humidity (%).
    """
    if chunk_years < 1:
        chunk_years = 4
    parts: List[pd.Series] = []
    cur = pd.Timestamp(start).normalize()
    end_ts = pd.Timestamp(end).normalize()
    headers = {"User-Agent": user_agent}

    while cur <= end_ts:
        chunk_end = min(cur + pd.DateOffset(years=chunk_years) - pd.DateOffset(days=1), end_ts)
        url = (
            f"{OPEN_METEO_ARCHIVE}?latitude={latitude}&longitude={longitude}"
            f"&start_date={cur.date()}&end_date={chunk_end.date()}"
            f"&daily={daily_param}&timezone=UTC"
        )
        try:
            r = requests.get(url, timeout=timeout, headers=headers)
            r.raise_for_status()
            js = r.json()
        except Exception as e:
            raise RealDataFetchError(
                f"Open-Meteo request failed for {cur.date()}–{chunk_end.date()}.\n"
                f"URL: {url}\nError: {e}\n"
                "Synthetic data is not used when use_real_api is true."
            ) from e

        daily = js.get("daily") or {}
        times = daily.get("time") or []
        values = daily.get(daily_param) or []
        if not times or not values:
            raise RealDataFetchError(
                f"Open-Meteo returned no daily data for {daily_param} "
                f"({cur.date()}–{chunk_end.date()}): {js}"
            )
        dfd = pd.DataFrame({"time": pd.to_datetime(times), daily_param: values})
        dfd = dfd.set_index("time").sort_index()
        if agg == "sum":
            m = dfd[daily_param].resample("MS").sum()
        elif agg == "mean":
            m = dfd[daily_param].resample("MS").mean()
        else:
            raise ValueError(f"Unknown agg {agg}")
        parts.append(m)
        cur = chunk_end + pd.DateOffset(days=1)

    series = pd.concat(parts).sort_index()
    series = series[~series.index.duplicated(keep="last")]
    return series


def _extreme_event_count(df: pd.DataFrame) -> pd.Series:
    """Simple monthly indicator from real series (no external disaster DB)."""
    t = df["temperature"]
    p = df["precipitation"] if "precipitation" in df.columns else None
    win = 360
    ta = t - t.rolling(win, min_periods=36).mean()
    ts = ta.rolling(win, min_periods=24).std().replace(0, np.nan)
    hot = (ta.abs() > 2 * ts).fillna(False)
    if p is not None:
        pq = p.rolling(win, min_periods=36).quantile(0.9)
        wet = (p > pq).fillna(False)
        ex = (hot | wet).astype(int)
    else:
        ex = hot.astype(int)
    return ex


def assemble_real_climate_dataframe(
    n_years: int = 60,
    config: Optional[Dict[str, Any]] = None,
) -> pd.DataFrame:
    """Fetch and merge real climate fields on a monthly DatetimeIndex (month-start).

    Raises:
        RealDataFetchError: On any required download/parsing failure.
    """
    cfg = config or {}
    timeout = float(cfg.get("timeout_seconds", 120))
    user_agent = str(cfg.get("user_agent", "ClimateML/1.0 (education; +https://github.com/)"))
    urls = {**DEFAULT_URLS, **(cfg.get("sources") or {})}
    temp_baseline_c = float(cfg.get("temp_baseline_c", 14.0))
    om = cfg.get("open_meteo") or {}
    lat = float(om.get("latitude", 40.0))
    lon = float(om.get("longitude", -100.0))
    chunk_years = int(om.get("chunk_years", 4))

    logger.info("Fetching real climate data (NASA GISTEMP, NOAA CO₂, OWID sea level, Open-Meteo)...")

    gtxt = _http_get_text(urls["gistemp"], timeout=timeout, user_agent=user_agent)
    temp_df = parse_gistemp_monthly(gtxt, temp_baseline_c=temp_baseline_c)

    ctxt = _http_get_text(urls["co2_mlo"], timeout=timeout, user_agent=user_agent)
    co2_df = parse_co2_mlo_csv(ctxt)

    sltxt = _http_get_text(urls["sea_level_owid"], timeout=timeout, user_agent=user_agent)
    sl_df = parse_owid_sea_level_csv(sltxt)

    # Open-Meteo: overlap with temperature record
    start = max(temp_df.index.min(), co2_df.index.min(), sl_df.index.min())
    end = min(temp_df.index.max(), co2_df.index.max(), sl_df.index.max())
    # Open-Meteo archive coverage (~1940+); tighten start if needed
    om_start = pd.Timestamp("1940-01-01")
    if start < om_start:
        logger.info("Restricting start date to %s for Open-Meteo precipitation/humidity.", om_start)
        start = max(start, om_start)

    if end <= start:
        raise RealDataFetchError(
            "Empty intersection of date ranges across temperature, CO₂, sea level, and Open-Meteo bounds."
        )

    precip = _open_meteo_monthly_from_daily(
        lat, lon, start, end,
        daily_param="precipitation_sum",
        agg="sum",
        timeout=timeout,
        user_agent=user_agent,
        chunk_years=chunk_years,
    ).rename("precipitation")

    humidity = _open_meteo_monthly_from_daily(
        lat, lon, start, end,
        daily_param="relative_humidity_2m_mean",
        agg="mean",
        timeout=timeout,
        user_agent=user_agent,
        chunk_years=chunk_years,
    ).rename("relative_humidity")

    precip_df = precip.to_frame()
    hum_df = humidity.to_frame()

    merged = temp_df.join(co2_df, how="inner").join(sl_df, how="inner")
    merged = merged.join(precip_df, how="inner").join(hum_df, how="inner")

    merged = merged.sort_index()
    merged = merged[~merged.index.duplicated(keep="last")]

    # Restrict to last n_years of contiguous monthly data
    if n_years and n_years > 0:
        end_m = merged.index.max()
        start_m = end_m - pd.DateOffset(years=n_years) + pd.DateOffset(months=1)
        merged = merged.loc[merged.index >= start_m]

    if len(merged) < 24:
        raise RealDataFetchError(
            f"Merged real climate series too short ({len(merged)} months). "
            "Try reducing n_years_synthetic or check data availability."
        )

    merged["co2_trend"] = merged["co2"].rolling(12, min_periods=1).mean()

    # Approximate tmax/tmin for dashboard/schema compatibility (not observed station extrema)
    merged["tmax"] = merged["temperature"] + 3.0
    merged["tmin"] = merged["temperature"] - 3.0
    merged["year"] = merged.index.year
    merged["month"] = merged.index.month

    merged["extreme_event_count"] = _extreme_event_count(merged)

    # Missing values: interpolation then edge fill (preprocessing will run again in pipeline)
    merged = merged.interpolate(method="time", limit_direction="both")
    merged = merged.ffill().bfill()

    # Explicit date column (CSV-friendly) while keeping a DatetimeIndex for the time-based pipeline
    merged["date"] = merged.index
    merged = merged[
        [
            "date",
            "temperature",
            "tmax",
            "tmin",
            "year",
            "month",
            "precipitation",
            "co2",
            "co2_trend",
            "sea_level_mm",
            "relative_humidity",
            "extreme_event_count",
        ]
    ]
    return merged
