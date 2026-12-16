"""Weather features of the load model, identical to notebook 1 (cell 22).

One ECMWF run (00:00 UTC on D-1) supplies the whole Berlin delivery day D.
Instantaneous fields are interpolated with shape-preserving PCHIP inside the
run and point; the preceding-hour mean radiation is integrated to ``rad_cum``
(Wh/m2 since local midnight, excluding the current quarter-hour).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator

TZ = "Europe/Berlin"
N_POINTS = 20
RENAME = {
    "datetime_run_utc": "dt_run_utc", "datetime_utc": "dt_utc",
    "temperature_2m": "temp", "wind_speed_10m": "wind",
    "shortwave_radiation": "rad", "shortwave_radiation_instant": "radinst",
}
INSTANT = ["temp", "wind", "radinst"]
REQUIRED_SOURCE = ["temperature_2m", "wind_speed_10m", "shortwave_radiation", "shortwave_radiation_instant"]
WEATHER_FEATURES = [f"{name}_{point}" for name in ("temp", "wind", "radinst", "rad_cum")
                    for point in range(1, N_POINTS + 1)]


def delivery_grid(day) -> pd.DatetimeIndex:
    """Quarter-hours of a Berlin calendar day (92/100 on DST days), in UTC."""
    day = pd.Timestamp(day).normalize()
    return pd.date_range(day.tz_localize(TZ), (day + pd.DateOffset(days=1)).tz_localize(TZ),
                         freq="15min", inclusive="left").tz_convert("UTC")


def expected_hours(run_day) -> pd.DatetimeIndex:
    """Hourly UTC stamps of D in Berlin plus one buffer hour on each side."""
    target = delivery_grid(pd.Timestamp(run_day) + pd.DateOffset(days=1))
    return pd.date_range(target[0] - pd.Timedelta(hours=1), target[-1].floor("h") + pd.Timedelta(hours=1),
                         freq="h")


def _point_quarters(group: pd.DataFrame) -> pd.DataFrame:
    hours = pd.DatetimeIndex(group["dt_utc"])
    quarters = pd.date_range(hours[0], hours[-1], freq="15min")
    hourly = group[INSTANT].to_numpy(dtype=np.float32)
    values = PchipInterpolator(np.arange(len(hours)), hourly, axis=0, extrapolate=False)(
        np.arange(len(quarters)) / 4).astype(np.float32)
    result = pd.DataFrame(values, columns=INSTANT, index=quarters)
    # A mean at 12:00 describes 11:00-12:00: it feeds the intervals starting 11:00..11:45.
    interval_end = quarters.floor("h") + pd.Timedelta(hours=1)
    rad = group.set_index("dt_utc")["rad"].reindex(interval_end).to_numpy(dtype=float)
    result["rad_quarter_hour"] = rad / 4
    return result


def weather_features(raw: pd.DataFrame, run_day) -> pd.DataFrame:
    """Return the 80 point features for delivery day ``run_day + 1``.

    Raises ValueError for any missing point, hour or non-finite value: a
    partial run must never become a silently averaged forecast input.
    """
    run_day = pd.Timestamp(run_day).normalize()
    if raw is None or raw.empty:
        raise ValueError(f"No ECMWF run for {run_day.date()}.")
    missing = set(REQUIRED_SOURCE + ["datetime_run_utc", "datetime_utc", "point_id"]).difference(raw.columns)
    if missing:
        raise ValueError(f"Weather run lacks columns: {sorted(missing)}")
    frame = raw.rename(columns=RENAME)[["dt_run_utc", "dt_utc", "point_id", "temp", "wind", "rad", "radinst"]].copy()
    frame["dt_run_utc"] = pd.to_datetime(frame.dt_run_utc, utc=True)
    frame["dt_utc"] = pd.to_datetime(frame.dt_utc, utc=True)
    frame = frame.loc[frame.dt_run_utc.eq(run_day.tz_localize("UTC"))]
    if frame.duplicated(["dt_utc", "point_id"]).any():
        raise ValueError("Weather run has duplicate point/hour rows.")
    if set(frame.point_id) != set(range(1, N_POINTS + 1)):
        raise ValueError(f"Weather run {run_day.date()} does not contain all {N_POINTS} points.")
    hours = expected_hours(run_day)
    targets = delivery_grid(run_day + pd.DateOffset(days=1))
    columns = {}
    for point, group in frame.sort_values(["point_id", "dt_utc"]).groupby("point_id"):
        if not pd.DatetimeIndex(group.dt_utc).as_unit("ns").equals(hours.as_unit("ns")):
            raise ValueError(f"Incomplete hourly grid for point {point} in run {run_day.date()}.")
        values = group[["temp", "wind", "rad", "radinst"]].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"Missing weather values for point {point} in run {run_day.date()}.")
        if (group[["rad", "radinst"]] < 0).any().any():
            raise ValueError("Radiation must be nonnegative.")
        quarters = _point_quarters(group).reindex(targets)
        if quarters.isna().any().any():
            raise ValueError("The delivery day requires a complete following-hour buffer.")
        rad_cum = quarters.rad_quarter_hour.cumsum() - quarters.rad_quarter_hour
        columns[f"temp_{point}"] = quarters.temp
        columns[f"wind_{point}"] = quarters.wind
        columns[f"radinst_{point}"] = quarters.radinst
        columns[f"rad_cum_{point}"] = rad_cum
    result = pd.DataFrame(columns, index=targets)[WEATHER_FEATURES]
    result.index.name = "dt_utc"
    result["dt_run_utc"] = run_day.tz_localize("UTC")
    return result
