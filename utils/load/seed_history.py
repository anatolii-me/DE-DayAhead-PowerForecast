"""One-off: prepend out-of-fold forecasts of the development period to the history.

    python -m utils.load.seed_history results/load_dev_period/load_dev_oof_2025-03-19_to_2026-05-14.parquet

The file needs a UTC index and ``prediction``/``actual`` columns (MW). Rows are
stored with provenance ``development``: the dashboard draws them in a grey band
and leaves them out of every metric. Existing rows always win.
"""

import sys
from pathlib import Path

import pandas as pd

from utils.load.dashboard import DEVELOPMENT
from utils.load.data import PUBLIC, save_parquet

TZ = "Europe/Berlin"


def seed(root: Path, source: Path) -> pd.DataFrame:
    path = root / PUBLIC / "predictions.parquet"
    history = pd.read_parquet(path)
    dev = pd.read_parquet(source)
    dev.index = pd.DatetimeIndex(pd.to_datetime(dev.index, utc=True))
    first_existing = pd.to_datetime(history.target_time, utc=True).min()
    dev = dev.loc[dev.index < first_existing].sort_index()
    if dev[["prediction", "actual"]].isna().any().any():
        raise ValueError("Development forecasts contain missing values.")
    rows = pd.DataFrame({
        "target_time": dev.index.astype(str), "prediction": dev.prediction.astype(float).to_numpy(),
        "actual": dev.actual.astype(float).to_numpy(),
        "day": [str(day.date()) for day in dev.index.tz_convert(TZ).tz_localize(None).normalize()],
        "provenance": DEVELOPMENT,
    })
    result = pd.concat([rows, history], ignore_index=True)
    save_parquet(result, path)
    return result


if __name__ == "__main__":
    frame = seed(Path(__file__).resolve().parents[2], Path(sys.argv[1]))
    print(frame.groupby("provenance").day.agg(["min", "max", "nunique"]))
