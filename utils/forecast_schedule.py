"""Scheduler gate shared by every daily model (standard library only).

Each model publishes into its own folder with the same layout:
``status.json``, ``issued/<D+1>.parquet`` and ``run_logs/<D>_recovery.json``.
The workflow asks this module, per model, whether a run is still needed and
whether the model missed its cutoff. New models only add an entry to MODELS.

    python -m utils.forecast_schedule due offshore      # prints run=true/false
    python -m utils.forecast_schedule report load       # fails after a missed cutoff
"""

from __future__ import annotations

import datetime
import json
import os
import sys
from pathlib import Path
from zoneinfo import ZoneInfo

BERLIN = ZoneInfo("Europe/Berlin")
CUTOFF = datetime.time(11, 30)
# model -> folder with its public artifacts
MODELS = {
    "offshore": Path("dashboard_data"),
    "load": Path("dashboard_data/load"),
}


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def is_complete(public: Path, now: datetime.datetime) -> bool:
    today = now.astimezone(BERLIN).date()
    target = str(today + datetime.timedelta(days=1))
    status = _read(public / "status.json")
    recovery = _read(public / "run_logs" / f"{today}_recovery.json")
    return (status.get("forecast_day") == target and status.get("forecast_status") == "issued"
            and status.get("fit_mode") == "fresh"
            # A model fitted without D-2 is refitted if D-2 arrives before the cutoff.
            and status.get("training_data_status", "complete") == "complete"
            and (public / "issued" / f"{target}.parquet").exists()
            and recovery.get("result") in ("issued_live", "reconstructed"))


def is_due(public: Path, now: datetime.datetime) -> bool:
    local = now.astimezone(BERLIN)
    in_window = now.astimezone(datetime.timezone.utc).hour >= 5 and local.time() < CUTOFF
    return in_window and not is_complete(public, now)


def report(public: Path, now: datetime.datetime) -> str | None:
    """An error message if the forecast is missing 11:30-12:00 Berlin."""
    local = now.astimezone(BERLIN)
    if not CUTOFF <= local.time() < datetime.time(12):
        return None
    status = _read(public / "status.json")
    target = str(local.date() + datetime.timedelta(days=1))
    if status.get("forecast_day") != target or status.get("forecast_status") != "issued":
        return f"No daily forecast in {public} by cutoff; inspect source status and attempt logs."
    if status.get("fit_mode") != "fresh":
        print(f"::warning::{public}: forecast uses the saved model; today's refit did not complete.")
    elif status.get("training_data_status", "complete") != "complete":
        print(f"::warning::{public}: today's model was fitted without D-2 ({status['training_data_status']}).")
    return None


def main(argv: list[str]) -> int:
    if len(argv) != 2 or argv[0] not in {"due", "report"} or argv[1] not in MODELS:
        print(__doc__)
        return 2
    command, model = argv
    now = datetime.datetime.now(datetime.timezone.utc)
    public = MODELS[model]
    if command == "due":
        line = f"run={str(is_due(public, now)).lower()}"
        print(line)
        if os.getenv("GITHUB_OUTPUT"):
            with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as output:
                output.write(line + "\n")
        return 0
    message = report(public, now)
    if message:
        print(message)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
