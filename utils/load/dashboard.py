"""Read-only data and metric helpers for the load tab of the dashboard.

The dashboard never fits a model. It joins the published history (seeded with
the notebook 4 out-of-fold holdout, then extended daily), today's forecast and
tomorrow's issued forecast into one chronological series.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from utils.offshore.dashboard import (
    BERLIN_TIMEZONE, CLEAN_HOLDOUT_START, WINDOW_ORDER, DashboardDataError, development_band, week_ago_index,
)

PUBLIC = Path("dashboard_data/load")
HISTORY_LOAD = Path("data/raw_data/load_model/load_actual_2024-03-14_to_2026-11-17.parquet")
# Percentage metrics first, then errors in MW, then R².
METRIC_ORDER = ["MAPE", "nMAE", "nRMSE", "Skill score", "MAE (MW)", "RMSE (MW)", "P90 error (MW)", "R²"]
# Days before the clean holdout were used for feature selection and tuning.
DEVELOPMENT = "development"


def _index(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    result.index = pd.DatetimeIndex(pd.to_datetime(result.target_time, utc=True), name="target_time_utc")
    return result.sort_index()


def _day_grid(day: pd.Timestamp) -> pd.DatetimeIndex:
    day = pd.Timestamp(day).tz_localize(None).normalize()
    return pd.date_range(day.tz_localize(BERLIN_TIMEZONE), (day + pd.DateOffset(days=1)).tz_localize(BERLIN_TIMEZONE),
                         freq="15min", inclusive="left").tz_convert("UTC")


def read_actuals(root: Path) -> pd.Series:
    cache = root / PUBLIC / "source_cache/load_actual.parquet"
    frame = pd.read_parquet(cache) if cache.exists() else pd.read_parquet(root / HISTORY_LOAD).set_index("dt_utc")
    series = frame.load_act.astype(float)
    series.index = pd.DatetimeIndex(pd.to_datetime(series.index, utc=True))
    return series.loc[np.isfinite(series) & series.gt(0)].sort_index()


def load_predictions(root: Path) -> pd.DataFrame:
    """History + today's forecast, with actual and weekly-persistence load in MW."""
    public = root / PUBLIC
    path = public / "predictions.parquet"
    if not path.exists():
        raise DashboardDataError("The load forecast history has not been published yet.")
    history = _index(pd.read_parquet(path))
    if history.empty:
        raise DashboardDataError("The load forecast history is empty.")
    actuals = read_actuals(root)
    observed = actuals.loc[history.index.min():]
    frame = history.reindex(history.index.union(observed.index))
    frame["actual_mw"] = observed.reindex(frame.index).combine_first(frame.actual.astype(float))
    frame["prediction_mw"] = frame.prediction.astype(float)
    last_observed = actuals.index.max()
    pending_path = public / "pending_predictions.parquet"
    if pending_path.exists():
        pending = _index(pd.read_parquet(pending_path))
        day = pending.index.min().tz_convert(BERLIN_TIMEZONE).normalize()
        if pending.index.equals(_day_grid(day)) and np.isfinite(pending.prediction).all() \
                and pending.index.min() > history.index.max():
            pending = pending.assign(prediction_mw=pending.prediction.astype(float),
                                     actual_mw=actuals.reindex(pending.index))
            frame = pd.concat([frame, pending[["prediction_mw", "actual_mw"]]])
    display_path = public / "display_actuals.parquet"
    if display_path.exists():
        display = pd.read_parquet(display_path)
        display.index = pd.to_datetime(display.index, utc=True)
        as_of = pd.to_datetime(display.as_of_utc, utc=True)
        display = display.loc[(display.index > last_observed) & (display.index + pd.Timedelta(minutes=15) <= as_of)]
        frame = frame.reindex(frame.index.union(display.index))
        frame.loc[display.index, "actual_mw"] = display.load_act.astype(float)
    frame = frame.loc[~frame.index.duplicated(keep="last")].sort_index()
    history_actual = actuals.combine_first(frame.actual_mw.dropna()).sort_index()
    frame["weekly_persistence_mw"] = history_actual.reindex(week_ago_index(frame.index)).to_numpy()
    # Scored rows: both a forecast and an observation for the same interval.
    frame["actual"] = frame.actual_mw
    frame["prediction"] = frame.prediction_mw
    frame["local_time"] = frame.index.tz_convert(BERLIN_TIMEZONE)
    return frame


def load_forward(root: Path, *, now: pd.Timestamp | None = None, allow_simulation: bool = False):
    """Tomorrow's (or today's) issued forecast if it is current and complete."""
    path = root / PUBLIC / "day_ahead_predictions.parquet"
    if not path.exists():
        return None
    frame = pd.read_parquet(path)
    if "simulation" in frame and frame.simulation.any() and not allow_simulation:
        raise DashboardDataError("Simulation forecasts cannot be displayed as live forecasts.")
    required = {"target_time", "prediction", "fitted_at_utc", "issued_at_utc", "weather_run_utc", "fit_mode"}
    if required.difference(frame.columns) or frame.empty:
        raise DashboardDataError("The issued load forecast is incomplete.")
    frame = _index(frame)
    target_day = frame.index.min().tz_convert(BERLIN_TIMEZONE).normalize()
    current = pd.Timestamp.now(tz=BERLIN_TIMEZONE) if now is None else pd.Timestamp(now).tz_convert(BERLIN_TIMEZONE)
    today = current.normalize()
    if target_day < today or target_day > today + pd.DateOffset(days=1):
        return None
    if not frame.index.equals(_day_grid(target_day)) or not np.isfinite(frame.prediction.astype(float)).all():
        raise DashboardDataError("The issued load forecast does not cover its whole delivery day.")
    issued = pd.to_datetime(frame.issued_at_utc, utc=True).iloc[0].tz_convert(BERLIN_TIMEZONE)
    gate = ((target_day - pd.DateOffset(days=1)).tz_localize(None) + pd.Timedelta(hours=12)).tz_localize(BERLIN_TIMEZONE)
    if issued.normalize() != target_day - pd.DateOffset(days=1) or issued >= gate:
        raise DashboardDataError("The load forecast was not issued on D-1 before the auction gate.")
    expected_run = (pd.Timestamp(target_day.date()) - pd.Timedelta(days=1)).tz_localize("UTC")
    if pd.to_datetime(frame.weather_run_utc, utc=True).ne(expected_run).any():
        raise DashboardDataError("The load forecast does not use the D-1 weather run.")
    frame["prediction_mw"] = frame.prediction.astype(float)
    frame["actual_mw"] = np.nan
    frame["local_time"] = frame.index.tz_convert(BERLIN_TIMEZONE)
    return frame


def period_metrics(frame: pd.DataFrame) -> dict:
    scored = frame.dropna(subset=["actual_mw", "prediction_mw"])
    if scored.empty:
        return {metric: None for metric in METRIC_ORDER} | {"observations": 0}
    actual = scored.actual_mw.to_numpy(dtype=float)
    error = scored.prediction_mw.to_numpy(dtype=float) - actual
    absolute = np.abs(error)
    mae = float(absolute.mean())
    rmse = float(np.sqrt(np.mean(error ** 2)))
    # Load has no installed capacity, so nMAE and nRMSE are normalised by the
    # mean actual load of the same window (nMAE is then the volume-weighted MAPE).
    mean_load = float(actual.mean())
    centered = float(np.sum((actual - actual.mean()) ** 2))
    paired = scored.dropna(subset=["weekly_persistence_mw"])
    skill = None
    if not paired.empty:
        baseline = float(np.mean(np.abs(paired.weekly_persistence_mw - paired.actual_mw)))
        model = float(np.mean(np.abs(paired.prediction_mw - paired.actual_mw)))
        skill = 1 - model / baseline if baseline > 0 else None
    return {
        "MAPE": float(np.mean(absolute / actual)),
        "MAE (MW)": mae,
        "RMSE (MW)": rmse,
        "nMAE": mae / mean_load,
        "nRMSE": rmse / mean_load,
        "P90 error (MW)": float(np.quantile(absolute, 0.9)),
        "Skill score": skill,
        "R²": float(1 - np.sum(error ** 2) / centered) if centered > 0 else None,
        "observations": int(len(scored)),
    }


def development_period(frame: pd.DataFrame):
    """(start, end) in Berlin time of the shown days before the clean holdout."""
    return development_band(frame.dropna(subset=["prediction_mw"]))


def metric_windows(frame: pd.DataFrame) -> pd.DataFrame:
    days = frame.index.tz_convert(BERLIN_TIMEZONE).normalize()
    scored_days = days[(frame.actual_mw.notna() & frame.prediction_mw.notna()).to_numpy()]
    latest = scored_days.max() if len(scored_days) else days.max()
    windows = {"Last year": frame.loc[days >= latest - pd.DateOffset(days=364)], "All history": frame,
               "Clean holdout": frame.loc[days >= CLEAN_HOLDOUT_START.tz_localize(BERLIN_TIMEZONE)]}
    records = []
    for window, part in windows.items():
        metrics = period_metrics(part)
        records += [{"window": window, "metric": metric, "value": metrics[metric],
                     "observations": metrics["observations"]} for metric in METRIC_ORDER]
    return pd.DataFrame.from_records(records)


def format_metric(metric: str, value) -> str:
    if value is None or pd.isna(value):
        return "—"
    if metric == "Skill score":
        return f"{float(value):+.1%}"
    if metric in {"MAPE", "nMAE", "nRMSE"}:
        return f"{float(value):.2%}"
    if metric == "R²":
        return f"{float(value):.3f}"
    return f"{float(value):,.0f} MW"
