"""Fit, persist and reload the frozen load model (notebook 4 protocol)."""

from __future__ import annotations

import gzip
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

TZ = "Europe/Berlin"


class LoadModelError(RuntimeError):
    """A forecast cannot be issued honestly from the available data."""


def selection_hash(selection: dict) -> str:
    identity = {key: selection[key] for key in ("regressor_params", "features", "train_days", "gap_days")}
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def build_model(selection: dict, n_jobs: int | None = None):
    import xgboost as xgb
    params = dict(selection["regressor_params"])
    params["n_jobs"] = n_jobs or os.cpu_count() or 1
    return xgb.XGBRegressor(**params)


def training_window(target_day: pd.Timestamp, selection: dict) -> tuple[pd.Timestamp, pd.Timestamp]:
    """[D-1-365, D-1) in Berlin calendar days, expressed in UTC."""
    day = pd.Timestamp(target_day).normalize()
    stop = day - pd.DateOffset(days=int(selection["gap_days"]))
    start = stop - pd.DateOffset(days=int(selection["train_days"]))
    return start.tz_localize(TZ).tz_convert("UTC"), stop.tz_localize(TZ).tz_convert("UTC")


def training_rows(dataset: pd.DataFrame, target_day: pd.Timestamp, selection: dict):
    """Complete training days of the rolling window; D-2 must be complete."""
    features = selection["features"]
    start, stop = training_window(target_day, selection)
    index = pd.date_range(start, stop, freq="15min", inclusive="left")
    train = dataset.reindex(index)
    days = index.tz_convert(TZ).tz_localize(None).normalize()
    complete = train.row_complete.astype("boolean").fillna(False).astype(bool).groupby(days).all()
    last_day = pd.Timestamp(target_day).normalize() - pd.DateOffset(days=2)
    if not bool(complete.get(last_day, False)):
        raise LoadModelError(f"Training data for D-2 ({last_day.date()}) are incomplete.")
    dropped = [str(day.date()) for day in complete.index[~complete]]
    if len(dropped) > int(selection.get("max_missing_train_days", 3)):
        raise LoadModelError(f"The training window has {len(dropped)} incomplete days.")
    train = train.loc[complete.reindex(days).to_numpy(dtype=bool)]
    values = train[features + [selection["target"]]].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise LoadModelError("Training rows contain non-finite features or labels.")
    return train, start, stop, dropped


def fit(dataset: pd.DataFrame, target_day: pd.Timestamp, selection: dict):
    train, start, stop, dropped = training_rows(dataset, target_day, selection)
    model = build_model(selection)
    model.fit(train[selection["features"]].to_numpy(dtype="float32"),
              train[selection["target"]].to_numpy(dtype="float32"), verbose=False)
    metadata = {"selection_hash": selection_hash(selection), "training_start_utc": str(start),
                "training_end_exclusive_utc": str(stop), "train_rows": int(len(train)),
                "dropped_train_days": dropped}
    return model, metadata


def target_features(dataset: pd.DataFrame, day: pd.Timestamp, selection: dict) -> pd.DataFrame:
    from utils.load.features import delivery_grid
    rows = dataset.reindex(delivery_grid(day))
    values = rows[selection["features"]].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise LoadModelError(f"Weather features for {pd.Timestamp(day).date()} are incomplete.")
    return rows


def predict(model, rows: pd.DataFrame, selection: dict) -> np.ndarray:
    prediction = np.asarray(model.predict(rows[selection["features"]].to_numpy(dtype="float32")), dtype=float)
    if not np.isfinite(prediction).all():
        raise LoadModelError("The model returned non-finite predictions.")
    return prediction


def save(model, metadata: dict, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    compressed = gzip.compress(bytes(model.get_booster().save_raw(raw_format="ubj")))
    metadata = {**metadata, "model_sha256": hashlib.sha256(compressed).hexdigest()}
    for name, payload in (("latest.ubj.gz", compressed),
                          ("metadata.json", (json.dumps(metadata, indent=2) + "\n").encode())):
        temporary = directory / f"{name}.tmp"
        temporary.write_bytes(payload)
        os.replace(temporary, directory / name)


def load_saved(directory: Path, selection: dict):
    meta_path, model_path = directory / "metadata.json", directory / "latest.ubj.gz"
    if not meta_path.exists() or not model_path.exists():
        raise LoadModelError("No previously fitted load model is available.")
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    compressed = model_path.read_bytes()
    if metadata.get("selection_hash") != selection_hash(selection):
        raise LoadModelError("The saved load model does not match the frozen selection.")
    if metadata.get("model_sha256") != hashlib.sha256(compressed).hexdigest():
        raise LoadModelError("The saved load model does not match its checksum.")
    model = build_model(selection)
    model.load_model(bytearray(gzip.decompress(compressed)))
    return model, metadata
