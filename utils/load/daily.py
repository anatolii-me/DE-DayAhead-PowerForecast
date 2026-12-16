"""Refresh load sources, issue tomorrow's load forecast and extend its history.

Run order mirrors the offshore pipeline:

* ``python -m utils.load.daily`` issues the forecast for D+1 (morning window).
* ``python -m utils.load.daily --offline --backtest`` afterwards scores every
  day that has no forecast yet. On the first run this fits the missing days
  retrospectively with the same rolling 365-day protocol, so the dashboard
  line stays continuous; issued forecasts are never replaced.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from utils.load import model as load_model
from utils.load.data import (
    FIRST_NEW_DAY, PUBLIC, assemble_dataset, day_complete, display_load, refresh_load,
    refresh_weather, save_parquet,
)
from utils.load.features import delivery_grid
from utils.load.model import LoadModelError

TZ = "Europe/Berlin"
MODEL_NAME = "XGBoost"
CUTOFF = pd.Timestamp("11:30").time()


def _write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, default=str) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def check_public_credentials(public: Path) -> None:
    key = os.getenv("ENTSOE_API_KEY", "")
    if key:
        secret = key.encode()
        for path in public.rglob("*"):
            if path.is_file() and secret in path.read_bytes():
                raise LoadModelError(f"Credential value found in public artifact: {path.name}")


def is_complete(root: Path, now: pd.Timestamp) -> bool:
    """True when tomorrow's fresh forecast and today's history are published."""
    from utils.forecast_schedule import is_complete as published
    return published(root / PUBLIC, now.to_pydatetime())


def _forecast_frame(targets, prediction, metadata, *, fitted_at, issued_at, mode, age, run_day, simulation):
    frame = pd.DataFrame({
        "target_time": targets.astype(str), "prediction": prediction, "model": MODEL_NAME,
        "fitted_at_utc": str(fitted_at), "issued_at_utc": str(issued_at), "fit_mode": mode,
        "model_age_days": age, "training_start_utc": metadata["training_start_utc"],
        "training_end_exclusive_utc": metadata["training_end_exclusive_utc"],
        "weather_run_utc": str(pd.Timestamp(run_day).tz_localize("UTC")),
        "train_rows": int(metadata["train_rows"]),
        "dropped_train_days": ", ".join(metadata["dropped_train_days"]),
    })
    if simulation:
        frame["simulation"] = True
    return frame


def issue_tomorrow(root: Path, dataset: pd.DataFrame, selection: dict, *, clock, simulation: bool):
    """Fresh fit when D-2 is complete; otherwise reuse the last saved fit."""
    public = root / PUBLIC
    now = clock().tz_convert(TZ)
    today = now.tz_localize(None).normalize()
    target = today + pd.DateOffset(days=1)
    gate = (today + pd.Timedelta(hours=12)).tz_localize(TZ)
    if now >= gate:
        raise LoadModelError("The day-ahead auction gate closed at 12:00 Europe/Berlin.")
    rows = load_model.target_features(dataset, target, selection)
    try:
        model, metadata = load_model.fit(dataset, target, selection)
        fitted_at = clock().tz_convert("UTC")
        metadata["fitted_at_utc"] = str(fitted_at)
        load_model.save(model, metadata, public / "model")
        mode, age = "fresh", 0
    except LoadModelError as fresh_error:
        model, metadata = load_model.load_saved(public / "model", selection)
        fitted_at = pd.Timestamp(metadata["fitted_at_utc"])
        age = (today - fitted_at.tz_convert(TZ).tz_localize(None).normalize()).days
        if age < 1:
            raise LoadModelError(f"Saved model has invalid fallback provenance ({fresh_error}).")
        mode = "reused"
        print(f"Fresh fit unavailable ({fresh_error}); reusing the model fitted {fitted_at}.")
    prediction = load_model.predict(model, rows, selection)
    issued_at = clock().tz_convert("UTC")
    if issued_at.tz_convert(TZ) >= gate:
        raise LoadModelError("The day-ahead auction gate closed before publication.")
    frame = _forecast_frame(delivery_grid(target), prediction, metadata, fitted_at=fitted_at,
                            issued_at=issued_at, mode=mode, age=age, run_day=today, simulation=simulation)
    save_parquet(frame, public / "issued" / f"{target.date()}.parquet")
    save_parquet(frame, public / "day_ahead_predictions.parquet")
    return frame


def _saved_forecast(public: Path, day: pd.Timestamp):
    """An issued (preferred) or reconstructed forecast for one delivery day."""
    for folder in ("issued", "reconstructed"):
        path = public / folder / f"{day.date()}.parquet"
        if path.exists():
            frame = pd.read_parquet(path)
            times = pd.DatetimeIndex(pd.to_datetime(frame.target_time, utc=True))
            if not times.equals(delivery_grid(day)) or not np.isfinite(frame.prediction).all():
                raise LoadModelError(f"Saved forecast for {day.date()} has an incomplete grid.")
            live = folder == "issued" and not frame.get("simulation", pd.Series(False)).any()
            return frame, "issued_live" if live else "reconstructed"
    return None, None


def _reconstruct(public: Path, dataset: pd.DataFrame, day: pd.Timestamp, selection: dict):
    rows = load_model.target_features(dataset, day, selection)
    model, metadata = load_model.fit(dataset, day, selection)
    now = pd.Timestamp.now(tz="UTC")
    frame = _forecast_frame(delivery_grid(day), load_model.predict(model, rows, selection), metadata,
                            fitted_at=now, issued_at=now, mode="reconstructed", age=0,
                            run_day=day - pd.DateOffset(days=1), simulation=False)
    save_parquet(frame, public / "reconstructed" / f"{day.date()}.parquet")
    return frame


def extend_backtest(root: Path, dataset: pd.DataFrame, selection: dict, today: pd.Timestamp) -> pd.DataFrame:
    """Add every missing day up to yesterday; refresh labels, never predictions."""
    public = root / PUBLIC
    path = public / "predictions.parquet"
    existing = pd.read_parquet(path) if path.exists() else pd.DataFrame(
        columns=["target_time", "prediction", "actual", "day", "provenance"])
    done = set()
    for day, rows in existing.groupby("day"):
        times = pd.DatetimeIndex(pd.to_datetime(rows.target_time, utc=True)).sort_values()
        if times.equals(delivery_grid(day)) and np.isfinite(rows.prediction).all():
            done.add(str(day))
    additions = []
    for day in pd.date_range(FIRST_NEW_DAY, today - pd.DateOffset(days=1), freq="D"):
        if str(day.date()) in done:
            continue
        frame, provenance = _saved_forecast(public, day)
        try:
            if frame is None:
                frame, provenance = _reconstruct(public, dataset, day, selection), "reconstructed"
        except LoadModelError as error:
            print(f"Backtest {day.date()}: skipped ({error})")
            continue
        additions.append(pd.DataFrame({
            "target_time": frame.target_time.astype(str), "prediction": frame.prediction.astype(float),
            "actual": np.nan, "day": str(day.date()), "provenance": provenance}))
        print(f"Backtest {day.date()}: {provenance}")
    if additions:
        existing = pd.concat([existing, *additions], ignore_index=True)
    if existing.empty:
        return existing
    # ENTSO-E revises observations: update labels only, keep issued predictions.
    times = pd.DatetimeIndex(pd.to_datetime(existing.target_time, utc=True))
    labels = dataset.load_act.reindex(times).to_numpy(dtype=float)
    available = np.isfinite(labels)
    existing["actual"] = existing.actual.astype(float)
    existing.loc[available, "actual"] = labels[available]
    existing = existing.assign(_t=times).sort_values("_t").drop_duplicates("target_time", keep="last").drop(columns="_t")
    save_parquet(existing.reset_index(drop=True), path)
    return existing


def recover_current_day(root: Path, dataset: pd.DataFrame, selection: dict, today: pd.Timestamp) -> None:
    """Show today's forecast: the one issued yesterday, or a reconstruction."""
    public = root / PUBLIC
    try:
        frame, provenance = _saved_forecast(public, today)
        if frame is None:
            frame, provenance = _reconstruct(public, dataset, today, selection), "reconstructed"
        frame = frame.assign(provenance=provenance)
        save_parquet(frame, public / "pending_predictions.parquet")
        result = {"day": str(today.date()), "result": provenance}
    except LoadModelError as error:
        result = {"day": str(today.date()), "result": "unavailable", "error": str(error)}
        print(f"Current-day recovery unavailable: {error}")
    _write_json(public / "run_logs" / f"{today.date()}_recovery.json", result)


def run(root: Path, *, update: bool = True, clock=None, simulation: bool = False,
        backtest: bool = False, fetch_weather=None) -> dict:
    root = Path(root).resolve()
    public = root / PUBLIC
    clock = clock or (lambda: pd.Timestamp.now(tz="UTC"))
    now = clock().tz_convert(TZ)
    today = now.tz_localize(None).normalize()
    target = today + pd.DateOffset(days=1)
    if update and not simulation:
        if now.tz_convert("UTC").hour < 5 or now.time() >= CUTOFF:
            print("Outside the morning publication window; no changes.")
            return {"result": "outside_window"}
        if is_complete(root, now) and not backtest:
            print("Fresh load forecast already published; no changes.")
            return {"result": "already_complete"}
    selection = _read_json(public / "frozen_selection.json")
    end_day = today - pd.DateOffset(days=1)
    events: list[dict] = []
    log = {"issue_day": str(today.date()), "forecast_day": str(target.date()),
           "started_at_utc": str(pd.Timestamp.now(tz="UTC")), "simulation": simulation}
    load = refresh_load(root, end_day, events, update=update)
    # Enough history for the earliest window this run can need (backtest + D+1).
    first_day = min(FIRST_NEW_DAY, today) - pd.DateOffset(days=int(selection["train_days"]) + 2)
    weather = refresh_weather(root, first_day, target, events, update=update, fetch=fetch_weather)
    dataset, coverage = assemble_dataset(weather, load, first_day, target, selection["features"])
    save_parquet(coverage.loc[FIRST_NEW_DAY - pd.DateOffset(days=7):].reset_index(), public / "daily_coverage.parquet")
    result = {}
    if update:
        state, reason, frame = "issued", None, None
        try:
            frame = issue_tomorrow(root, dataset, selection, clock=clock, simulation=simulation)
        except LoadModelError as error:
            state, reason = ("weather_unavailable" if not coverage.weather_available.get(target, False)
                             else "fit_failed"), str(error)
            print(f"Load forecast withheld: {reason}")
        observed = display_load(root, clock(), events) if frame is not None else None
        latest_actual = load.load_act.dropna().index.max()
        if observed is not None and not observed.empty:
            latest_actual = max(latest_actual, observed.index.max())
        status = {
            "model": "load", "simulation": simulation, "issue_day": str(today.date()),
            "forecast_day": str(target.date()), "forecast_status": state,
            "fit_mode": None if frame is None else str(frame.fit_mode.iloc[0]),
            "fitted_at_utc": None if frame is None else str(frame.fitted_at_utc.iloc[0]),
            "model_age_days": None if frame is None else int(frame.model_age_days.iloc[0]),
            "training_data_status": "complete" if day_complete(load, end_day)
            else f"ENTSO-E load for {end_day.date()} incomplete",
            "latest_actual_utc": str(latest_actual), "last_updated_utc": str(pd.Timestamp.now(tz="UTC")),
            "failure_reason": reason,
        }
        _write_json(public / "status.json", status)
        log.update({"result": state, "fit_mode": status["fit_mode"], "failure_reason": reason,
                    "source_events": [{k: v for k, v in e.items() if k != "detail"} for e in events],
                    "completed_at_utc": status["last_updated_utc"]})
        _write_json(public / "run_logs" / f"{today.date()}.json", log)
        result = status
    if backtest:
        extend_backtest(root, dataset, selection, today)
        recover_current_day(root, dataset, selection, today)
    check_public_credentials(public)
    complete = int(coverage.loc[FIRST_NEW_DAY:].row_complete.sum()) if not coverage.loc[FIRST_NEW_DAY:].empty else 0
    print(f"Load: complete new source days {complete}; latest training day {end_day.date()}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--offline", action="store_true", help="Use cached sources; do not issue a forecast")
    parser.add_argument("--backtest", action="store_true", help="Score missing days and recover today")
    args = parser.parse_args()
    from dotenv import load_dotenv
    load_dotenv(args.project_root / ".env", override=False)
    try:
        run(args.project_root, update=not args.offline, backtest=args.backtest)
    except Exception as exc:
        now = pd.Timestamp.now(tz="UTC")
        _write_json(args.project_root / PUBLIC / "run_logs" / f"{now.tz_convert(TZ).date()}_{now:%H%M%S%f}_error.json",
                    {"at_utc": str(now), "result": "pipeline_error", "error_type": type(exc).__name__})
        # API exception messages can contain credential-bearing request URLs.
        raise SystemExit(f"Load pipeline failed: {type(exc).__name__}") from None


if __name__ == "__main__":
    main()
