"""Incremental sources of the load model: ENTSO-E actual load and ECMWF runs.

Frozen research inputs stay untouched in ``data/``; every newer day is cached
under ``dashboard_data/load/source_cache``. A missing or partial day is never
interpolated: it is marked incomplete and retried by the next scheduled run.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import time
import uuid
from pathlib import Path

import numpy as np
import pandas as pd

from utils.load.calendar import calendar_features
from utils.load.features import WEATHER_FEATURES, delivery_grid, weather_features

TZ = "Europe/Berlin"
PUBLIC = Path("dashboard_data/load")
HISTORY_WEATHER = Path(
    "data/clean_data/load_model/load_ECMWF_weather_w_humidity_prec_radinst_2024-03-14_to_2026-11-16.parquet")
HISTORY_LOAD = Path("data/raw_data/load_model/load_actual_2024-03-14_to_2026-11-17.parquet")
POINTS_FILE = Path("data/raw_data/load_model/load_ECMWF_singleruns_2026-06-24_to_2026-11-17_points.json")
# First delivery day that is not covered by the frozen research snapshots.
FIRST_NEW_DAY = pd.Timestamp("2026-11-18")
REVISION_DAYS = 7
MAX_CONSECUTIVE_FAILURES = 3


def save_parquet(frame: pd.DataFrame, path: Path) -> None:
    """Replace a file only after its new version is completely written."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        frame.to_parquet(temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def load_points(root: Path) -> dict[int, list]:
    """The 20 requested grid coordinates frozen with the research downloads."""
    table = json.loads((root / POINTS_FILE).read_text(encoding="utf-8"))["data"]
    return {int(row["point_id"]): [row["longitude"], row["latitude"], row["region"]] for row in table}


def _local_day(timestamp: pd.Timestamp) -> pd.Timestamp:
    return timestamp.tz_convert(TZ).tz_localize(None).normalize()


# --------------------------------------------------------------------------- load
def read_load(root: Path) -> pd.DataFrame:
    """Cached actual load (MW) indexed by UTC interval start."""
    cache = root / PUBLIC / "source_cache/load_actual.parquet"
    if cache.exists():
        frame = pd.read_parquet(cache)
    else:
        frame = pd.read_parquet(root / HISTORY_LOAD).set_index("dt_utc")
    frame.index = pd.DatetimeIndex(pd.to_datetime(frame.index, utc=True), name="dt_utc")
    return frame[["load_act"]].sort_index()


def fetch_load_day(day: pd.Timestamp, client) -> pd.Series:
    """Valid ENTSO-E 'Actual Load' intervals of one Berlin day (may be partial)."""
    fresh = client.query_load("DE_LU", start=day.tz_localize(TZ),
                              end=(day + pd.DateOffset(days=1)).tz_localize(TZ))
    if isinstance(fresh, pd.DataFrame):
        if "Actual Load" not in fresh.columns:
            raise ValueError("ENTSO-E response has no Actual Load column.")
        fresh = fresh["Actual Load"]
    fresh.index = pd.to_datetime(fresh.index, utc=True)
    fresh = fresh.loc[~fresh.index.duplicated(keep="last")].reindex(delivery_grid(day))
    return fresh.loc[np.isfinite(fresh) & fresh.gt(0)]


def merge_load(cached: pd.DataFrame, fresh: pd.Series) -> pd.DataFrame:
    """Revised valid values win; intervals absent from a response are kept."""
    combined = pd.concat([fresh.rename("load_act").to_frame(), cached])
    combined = combined.loc[~combined.index.duplicated(keep="first")].sort_index()
    combined.index.name = "dt_utc"
    return combined


def _entsoe_client():
    key = os.getenv("ENTSOE_API_KEY")
    if not key:
        return None
    from entsoe import EntsoePandasClient
    return EntsoePandasClient(api_key=key, timeout=30, retry_count=2, retry_delay=2)


def day_complete(load: pd.DataFrame, day: pd.Timestamp) -> bool:
    values = load.load_act.reindex(delivery_grid(day))
    return bool(np.isfinite(values).all() and values.gt(0).all())


def refresh_load(root: Path, end_day: pd.Timestamp, events: list, *, update: bool = True) -> pd.DataFrame:
    """Fill missing days since FIRST_NEW_DAY and re-request the recent week."""
    load = read_load(root)
    if not update:
        return load
    client = None
    failures = 0
    for day in pd.date_range(FIRST_NEW_DAY, end_day, freq="D"):
        recent = day >= end_day - pd.Timedelta(days=REVISION_DAYS - 1)
        if day_complete(load, day) and not recent:
            continue
        if failures >= MAX_CONSECUTIVE_FAILURES:
            events.append({"source": "load", "day": str(day.date()), "status": "paused after repeated errors"})
            break
        client = client or _entsoe_client()
        if client is None:
            events.append({"source": "load", "day": str(day.date()), "status": "missing API key"})
            break
        try:
            fresh = fetch_load_day(day, client)
            if fresh.empty:
                raise ValueError("No valid load intervals were returned.")
            load = merge_load(load, fresh)
            save_parquet(load, root / PUBLIC / "source_cache/load_actual.parquet")
            events.append({"source": "load", "day": str(day.date()),
                           "status": f"received {len(fresh)}/{len(delivery_grid(day))}"})
            failures = 0
        except Exception as exc:  # API messages may contain credential-bearing URLs
            failures += 1
            events.append({"source": "load", "day": str(day.date()), "status": type(exc).__name__})
        time.sleep(0.3)
    return load


def display_load(root: Path, now: pd.Timestamp, events: list) -> pd.DataFrame | None:
    """Completed intraday intervals of today, for display only (never training)."""
    day = _local_day(now)
    client = _entsoe_client()
    try:
        if client is None:
            raise ValueError("missing API key")
        observed = fetch_load_day(day, client)
        observed = observed.loc[observed.index + pd.Timedelta(minutes=15) <= now].rename("load_act").to_frame()
        observed["as_of_utc"] = str(now.tz_convert("UTC"))
        save_parquet(observed, root / PUBLIC / "display_actuals.parquet")
        events.append({"source": "load display", "day": str(day.date()),
                       "status": f"received {len(observed)} completed intervals"})
        return observed
    except Exception as exc:
        events.append({"source": "load display", "day": str(day.date()),
                       "status": str(exc) if isinstance(exc, ValueError) else type(exc).__name__})
        return None


# ------------------------------------------------------------------------ weather
def _history_runs(root: Path) -> pd.DataFrame:
    return pd.read_parquet(root / HISTORY_WEATHER)


def raw_run(root: Path, run_day: pd.Timestamp, history: pd.DataFrame | None) -> pd.DataFrame | None:
    path = root / PUBLIC / "source_cache/weather" / f"{run_day.date()}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    if history is not None:
        rows = history.loc[pd.to_datetime(history.datetime_run_utc, utc=True).eq(run_day.tz_localize("UTC"))]
        if not rows.empty:
            return rows
    return None


def _code_hash() -> str:
    from utils.load import features as module
    payload = Path(module.__file__).read_bytes()
    versions = {name: importlib.metadata.version(name) for name in ("numpy", "pandas", "scipy")}
    return hashlib.sha256(payload + json.dumps(versions, sort_keys=True).encode()).hexdigest()[:16]


def run_features(root: Path, run_day: pd.Timestamp, raw: pd.DataFrame) -> pd.DataFrame:
    """Reuse derived features until the raw run or the transformation changes."""
    if raw is None or raw.empty:
        raise ValueError(f"No ECMWF run for {run_day.date()}.")
    normalized = raw.sort_values(["datetime_run_utc", "datetime_utc", "point_id"]).reset_index(drop=True)
    raw_hash = hashlib.sha256(pd.util.hash_pandas_object(
        normalized[["point_id", "temperature_2m", "wind_speed_10m", "shortwave_radiation",
                    "shortwave_radiation_instant"]], index=False).values.tobytes()).hexdigest()[:16]
    path = root / PUBLIC / "source_cache/features" / f"{run_day.date()}_{raw_hash}_{_code_hash()}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    result = weather_features(normalized, run_day)
    save_parquet(result, path)
    return pd.read_parquet(path)


def refresh_weather(root: Path, first_day: pd.Timestamp, last_day: pd.Timestamp, events: list,
                    *, update: bool = True, fetch=None) -> pd.DataFrame:
    """Return features for delivery days first_day..last_day; fetch missing runs."""
    history = _history_runs(root)
    fetch = fetch or _fetch_run
    points = load_points(root)
    frames = []
    failures = 0
    for day in pd.date_range(first_day, last_day, freq="D"):
        run = day - pd.DateOffset(days=1)
        raw = raw_run(root, run, history)
        try:
            frames.append(run_features(root, run, raw))
            continue
        except ValueError as cached_error:
            reason = str(cached_error)
        if not update or day < FIRST_NEW_DAY or failures >= MAX_CONSECUTIVE_FAILURES:
            events.append({"source": "weather", "day": str(day.date()), "status": "unavailable", "detail": reason})
            continue
        try:
            raw = fetch(run, points)
            weather_features(raw, run)  # validate before caching
            save_parquet(raw, root / PUBLIC / "source_cache/weather" / f"{run.date()}.parquet")
            frames.append(run_features(root, run, raw))
            events.append({"source": "weather", "day": str(day.date()), "status": "updated"})
            failures = 0
        except Exception as exc:
            failures += 1
            events.append({"source": "weather", "day": str(day.date()), "status": type(exc).__name__,
                           "detail": str(exc) if isinstance(exc, ValueError) else "Weather request failed"})
    if not frames:
        return pd.DataFrame(columns=WEATHER_FEATURES, index=pd.DatetimeIndex([], tz="UTC", name="dt_utc"))
    return pd.concat(frames).sort_index()


def _fetch_run(run_day: pd.Timestamp, points: dict) -> pd.DataFrame:
    from utils.weather import fetch_load_weather
    date = str(pd.Timestamp(run_day).date())
    return fetch_load_weather(date, date, points=points)


# ------------------------------------------------------------------------ dataset
def assemble_dataset(weather: pd.DataFrame, load: pd.DataFrame, first_day: pd.Timestamp,
                     last_day: pd.Timestamp, features: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Join calendar, weather and target on the complete quarter-hour grid."""
    index = pd.date_range(first_day.tz_localize(TZ), (last_day + pd.DateOffset(days=1)).tz_localize(TZ),
                          freq="15min", inclusive="left").tz_convert("UTC")
    index.name = "dt_utc"
    dataset = calendar_features(index)
    dataset = dataset.join(weather.reindex(index)[WEATHER_FEATURES])
    dataset["load_act"] = load.load_act.reindex(index)
    dataset["weather_available"] = np.isfinite(dataset[WEATHER_FEATURES].to_numpy(dtype=float)).all(axis=1)
    dataset["load_available"] = np.isfinite(dataset.load_act) & dataset.load_act.gt(0)
    dataset["row_complete"] = dataset.weather_available & dataset.load_available
    days = index.tz_convert(TZ).tz_localize(None).normalize()
    coverage = dataset.groupby(days)[["weather_available", "load_available", "row_complete"]].all()
    coverage.index.name = "day"
    missing = set(features).difference(dataset.columns)
    if missing:
        raise ValueError(f"Dataset lacks model features: {sorted(missing)}")
    return dataset, coverage
