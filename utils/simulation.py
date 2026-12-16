"""Developer-only production rehearsal of every daily model in one sandbox.

Copies the published artifacts into a new directory, then runs each selected
model exactly like the scheduled workflow would at 10:00 Berlin time on the
issue day: forecast for D+1 first, then the retrospective scores. Models run
one after another in the same sandbox but write only to their own folders.

    python -m utils.simulation --output results/simulations/both
    python -m utils.simulation --issue-day 2026-12-10 --output results/simulations/replay
    python -m utils.simulation --preview results/simulations/both
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

import pandas as pd

from utils.load import data as load_data
from utils.load.calendar import SCHOOL_HOLIDAYS

SOURCE = Path(__file__).resolve().parents[1]
MODELS = ("offshore", "load")


def prepare(source: Path, destination: Path, day: pd.Timestamp) -> None:
    """Create the sandbox and hide everything after the logical issue time."""
    from utils.offshore.simulation import prepare as prepare_offshore
    prepare_offshore(source, destination)
    for path in (load_data.HISTORY_WEATHER, load_data.HISTORY_LOAD, load_data.POINTS_FILE,
                 SCHOOL_HOLIDAYS.relative_to(source)):
        target = destination / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / path, target)
    start = day.tz_localize("Europe/Berlin").tz_convert("UTC")
    offshore = destination / "dashboard_data"
    for name in ("historical_predictions.parquet", "latest_predictions.parquet"):
        frame = pd.read_parquet(offshore / name)
        frame.loc[pd.to_datetime(frame.target_time, utc=True) < start].to_parquet(offshore / name)
    public = destination / load_data.PUBLIC
    predictions = public / "predictions.parquet"
    if predictions.exists():
        frame = pd.read_parquet(predictions)
        frame.loc[pd.to_datetime(frame.target_time, utc=True) < start].to_parquet(predictions)
    for folder in ("issued", "reconstructed"):
        for path in (public / folder).glob("*.parquet"):
            if pd.Timestamp(path.stem) >= day:
                path.unlink()
    cache = public / "source_cache/load_actual.parquet"
    if cache.exists():
        frame = pd.read_parquet(cache)
        frame.loc[pd.to_datetime(frame.index, utc=True) < start].to_parquet(cache)


def run_models(destination: Path, logical_time: pd.Timestamp, models: list[str]) -> dict:
    from utils.load.daily import run as run_load
    from utils.offshore.daily import run as run_offshore
    runners = {"offshore": run_offshore, "load": run_load}
    clock = lambda: logical_time  # noqa: E731
    results = {}
    for model in models:
        started = time.perf_counter()
        try:
            runners[model](destination, clock=clock, simulation=True)
            runners[model](destination, update=False, clock=clock, simulation=True, backtest=True)
            outcome = "complete"
        except Exception as exc:  # one model must not hide the other's result
            traceback.print_exc()
            outcome = f"failed: {type(exc).__name__}"
        results[model] = {"result": outcome, "seconds": round(time.perf_counter() - started, 1)}
        print(f"{model}: {outcome} in {results[model]['seconds']} s")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--issue-day", help="Local issue day YYYY-MM-DD; defaults to today")
    parser.add_argument("--output", type=Path, help="New sandbox directory")
    parser.add_argument("--models", default=",".join(MODELS), help="Comma-separated subset of " + ", ".join(MODELS))
    parser.add_argument("--preview", type=Path, help="Preview an existing simulation on localhost")
    args = parser.parse_args()
    if args.preview:
        destination = args.preview.resolve()
        if json.loads((destination / "simulation.json").read_text()).get("simulation") is not True:
            parser.error("Preview requires a simulation manifest.")
        env = {k: v for k, v in os.environ.items() if not k.startswith("OFFSHORE_")}
        env["OFFSHORE_SIMULATION_ROOT"] = str(destination)
        subprocess.run([sys.executable, "-m", "streamlit", "run", str(SOURCE / "dashboard.py"),
                        "--server.address", "127.0.0.1"], env=env, check=True)
        return
    models = [name.strip() for name in args.models.split(",") if name.strip()]
    if not models or set(models) - set(MODELS):
        parser.error(f"--models must be a subset of {', '.join(MODELS)}")
    today = pd.Timestamp.now(tz="Europe/Berlin").tz_localize(None).normalize()
    day = pd.Timestamp(args.issue_day or today.date()).normalize()
    if day > today:
        parser.error("Issue day must be no later than today.")
    if day <= load_data.FIRST_NEW_DAY and "load" in models:
        parser.error(f"Load replay history starts on {load_data.FIRST_NEW_DAY.date()}.")
    logical_time = (day + pd.Timedelta(hours=10)).tz_localize("Europe/Berlin").tz_convert("UTC")
    destination = (args.output or SOURCE / "results/simulations" / pd.Timestamp.now(tz="UTC").strftime(
        "%Y%m%dT%H%M%S%f")).resolve()
    prepare(SOURCE, destination, day)
    from dotenv import load_dotenv
    load_dotenv(SOURCE / ".env", override=False)
    for key in [key for key in os.environ if key.startswith("OFFSHORE_")]:
        del os.environ[key]
    manifest = {"simulation": True, "issue_day": str(day.date()), "logical_time": str(logical_time),
                "executed_at_utc": str(pd.Timestamp.now(tz="UTC")), "models": models,
                "note": "Revised historical sources; not a point-in-time market backtest."}
    (destination / "simulation.json").write_text(json.dumps(manifest, indent=2))
    manifest["results"] = run_models(destination, logical_time, models)
    (destination / "simulation.json").write_text(json.dumps(manifest, indent=2))
    print(f"Simulation saved to {destination}")
    print(f'Preview: python -m utils.simulation --preview "{destination}"')


if __name__ == "__main__":
    main()
