"""Print a simulation's outcome as workflow annotations (readable via the API)."""
import json
import sys
from pathlib import Path

import pandas as pd

root = Path(sys.argv[1])
manifest = json.loads((root / "simulation.json").read_text())
print(f"::notice title=simulation::issue day {manifest['issue_day']}; results {json.dumps(manifest.get('results', {}))}")
for name, public in (("offshore", root / "dashboard_data"), ("load", root / "dashboard_data/load")):
    status_path = public / "status.json"
    if not status_path.exists():
        print(f"::warning title={name}::no status.json")
        continue
    status = json.loads(status_path.read_text())
    keys = ("forecast_day", "forecast_status", "fit_mode", "training_data_status", "failure_reason")
    print(f"::notice title={name} status::" + "; ".join(f"{k}={status.get(k)}" for k in keys))
    recovery = sorted((public / "run_logs").glob("*_recovery.json"))
    if recovery:
        print(f"::notice title={name} today::{json.dumps(json.loads(recovery[-1].read_text()))}")
    forward = public / "day_ahead_predictions.parquet"
    if forward.exists():
        frame = pd.read_parquet(forward)
        column = "prediction_mw" if "prediction_mw" in frame else "prediction"
        print(f"::notice title={name} D+1::{len(frame)} intervals, {column} min {frame[column].min():,.0f} "
              f"mean {frame[column].mean():,.0f} max {frame[column].max():,.0f}")
load = root / "dashboard_data/load/predictions.parquet"
if load.exists():
    frame = pd.read_parquet(load)
    for provenance, part in frame.groupby("provenance"):
        scored = part.dropna(subset=["actual"])
        mae = (scored.prediction - scored.actual).abs().mean() if not scored.empty else float("nan")
        mape = ((scored.prediction - scored.actual).abs() / scored.actual).mean() if not scored.empty else float("nan")
        print(f"::notice title=load history {provenance}::days {part.day.min()}..{part.day.max()} "
              f"({part.day.nunique()}), MAE {mae:,.0f} MW, MAPE {mape:.2%}")
