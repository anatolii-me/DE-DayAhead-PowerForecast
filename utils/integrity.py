"""Train on the ENTSO-E actuals that are published today, like a live forecast.

ENTSO-E replaces provisional actuals about three months later (September 2026
load on 10 December 2026), while the forecast jobs re-request only the last
seven days. ``refresh`` therefore downloads the whole training window once a
day. A revision enters the training data on the day it is first seen, and
``revisions/<date>.json`` records when that was. Saved forecasts are never
recomputed with it: they did not know the revised values.

    python -m utils.integrity refresh --model load  # daily, before the forecast
    python -m utils.integrity check                 # weekly, compares only

Periods that ENTSO-E does not return keep their last cached values. ``check``
exits with 1 when the caches still differ from the published values.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

TZ = "Europe/Berlin"
CHECK_DAYS = 395  # the 365-day training window plus a margin
PUBLIC = {"load": Path("dashboard_data/load"), "offshore": Path("dashboard_data")}
CHANGED_MW = 1.0  # smaller differences are rounding
# Mean absolute change of a day (MW) from which the check raises an alarm.
MATERIAL_MW = {"load": 100.0, "offshore": 50.0}
# A daily mean absolute change above this is treated as a faulty response.
SUSPICIOUS_MW = {"load": 8000.0, "offshore": 2000.0}


def local_days(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    return index.tz_convert(TZ).tz_localize(None).normalize()


# ------------------------------------------------------------------------ sources
def read_cache(root: Path, model: str) -> pd.Series:
    if model == "load":
        from utils.load.data import read_load
        return read_load(root).load_act.astype(float)
    frame = pd.read_parquet(root / "dashboard_data/source_cache/generation.parquet")
    frame.index = pd.to_datetime(frame.index, utc=True)
    return frame.gen_wind_off_act.astype(float).sort_index()


def query(client, model: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.Series:
    """Valid published intervals of [start, end) in MW, indexed by UTC."""
    if model == "load":
        fresh = client.query_load("DE_LU", start=start, end=end)
        columns = [c for c in getattr(fresh, "columns", []) if c == "Actual Load"]
    else:
        fresh = client.query_generation("DE_LU", start=start, end=end, psr_type="B18")
        columns = [c for c in getattr(fresh, "columns", []) if "Actual Aggregated" in str(c)]
        columns = columns or [c for c in getattr(fresh, "columns", [])
                              if "Wind Offshore" in str(c) and "Consumption" not in str(c)]
    if isinstance(fresh, pd.DataFrame):
        if len(columns) != 1:
            raise ValueError("Unexpected ENTSO-E columns.")
        fresh = fresh[columns[0]]
    fresh = fresh.astype(float)
    fresh.index = pd.to_datetime(fresh.index, utc=True)
    fresh = fresh.loc[~fresh.index.duplicated(keep="last")].sort_index()
    fresh = fresh.loc[(fresh.index >= start) & (fresh.index < end)]
    return fresh.loc[np.isfinite(fresh) & (fresh.gt(0) if model == "load" else fresh.ge(0))]


def download(client, model: str, first: pd.Timestamp, last: pd.Timestamp, *, attempts: int = 4,
             budget_seconds: float = 1200) -> tuple[pd.Series, list[str]]:
    """Published values for local days first..last and the periods that failed."""
    parts, failed = [], []
    deadline = time.monotonic() + budget_seconds
    start = first
    while start <= last:
        stop = min(start + pd.offsets.MonthBegin(1), last + pd.DateOffset(days=1))
        for attempt in range(1, attempts + 1):
            if time.monotonic() > deadline:
                failed.append(f"{start.date()} to {(stop - pd.DateOffset(days=1)).date()}")
                break
            try:
                parts.append(query(client, model, start.tz_localize(TZ), stop.tz_localize(TZ)))
                break
            except Exception as exc:  # messages may contain credential-bearing URLs
                print(f"{model} {start.date()}: attempt {attempt} failed ({type(exc).__name__})", flush=True)
                if attempt == attempts:
                    failed.append(f"{start.date()} to {(stop - pd.DateOffset(days=1)).date()}")
                else:
                    time.sleep(10 * attempt)
        start = stop
    empty = pd.Series(dtype=float, index=pd.DatetimeIndex([], tz="UTC"))
    return (pd.concat(parts).sort_index() if parts else empty), failed


# --------------------------------------------------------------------- comparison
def compare(cached: pd.Series, fresh: pd.Series) -> pd.DataFrame:
    """Per local day: changed or newly published intervals and their size in MW."""
    old = cached.reindex(fresh.index)
    difference = fresh - old
    table = pd.DataFrame({
        "changed": difference.abs().gt(CHANGED_MW),
        "added": old.isna(),
        "mean_mw": difference,
        "mean_abs_mw": difference.abs(),
        "max_abs_mw": difference.abs(),
    }).groupby(local_days(fresh.index)).agg(
        {"changed": "sum", "added": "sum", "mean_mw": "mean", "mean_abs_mw": "mean", "max_abs_mw": "max"})
    table.index.name = "day"
    return table.loc[table.changed.gt(0) | table.added.gt(0)]


def material(table: pd.DataFrame, model: str) -> pd.DataFrame:
    return table.loc[table.mean_abs_mw.ge(MATERIAL_MW[model]) | table.added.gt(0)]


def compare_model(root: Path, model: str, client, today: pd.Timestamp, **limits):
    first = today - pd.DateOffset(days=CHECK_DAYS)
    # Newer days are still being completed by the daily job.
    fresh, failed = download(client, model, first, today - pd.DateOffset(days=2), **limits)
    return fresh, compare(read_cache(root, model), fresh), failed


def report(model: str, table: pd.DataFrame, failed: list[str]) -> str:
    alarm = material(table, model)
    lines = [f"### {model}", "", f"Changed days: {len(table)}, of them material: {len(alarm)}."]
    if failed:
        lines.append("Not checked, ENTSO-E did not answer: " + "; ".join(failed) + ".")
    if not alarm.empty:
        lines += ["", "| day | changed | added | mean, MW | mean abs, MW | max abs, MW |",
                  "|---|---:|---:|---:|---:|---:|"]
        lines += [f"| {day.date()} | {int(row.changed)} | {int(row.added)} | {row.mean_mw:+.0f} "
                  f"| {row.mean_abs_mw:.0f} | {row.max_abs_mw:.0f} |" for day, row in alarm.iterrows()]
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------ daily refresh
def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def write_cache(root: Path, model: str, fresh: pd.Series) -> None:
    """Published values win; intervals absent from the response are kept."""
    if model == "load":
        from utils.load.data import merge_load, read_load, save_parquet
        save_parquet(merge_load(read_load(root), fresh), root / PUBLIC["load"] / "source_cache/load_actual.parquet")
        return
    from utils.offshore.final_data import merge_generation, save_parquet
    path = root / PUBLIC["offshore"] / "source_cache/generation.parquet"
    cached = pd.read_parquet(path)
    cached.index = pd.to_datetime(cached.index, utc=True)
    save_parquet(merge_generation(cached, fresh.to_frame("gen_wind_off_act")), path)


def refresh(root: Path, model: str, client, today: pd.Timestamp, **limits) -> dict:
    """Accept published revisions of the whole window once a day and log them."""
    folder = root / PUBLIC[model] / "revisions"
    marker = folder / "last_refresh.json"
    previous = _read_json(marker)
    if previous.get("day") == str(today.date()) and not previous.get("not_downloaded"):
        print(f"{model}: already refreshed today.")
        return previous
    fresh, table, failed = compare_model(root, model, client, today, **limits)
    suspicious = table.index[table.mean_abs_mw.gt(SUSPICIOUS_MW[model])]
    accepted = table.loc[~table.index.isin(suspicious)]
    fresh = fresh.loc[local_days(fresh.index).isin(accepted.index)]
    now = str(pd.Timestamp.now(tz="UTC"))
    if not fresh.empty:
        write_cache(root, model, fresh)
        path = folder / f"{today.date()}.json"
        journal = _read_json(path)
        days = journal.get("days", {})
        for day, row in accepted.iterrows():
            days[str(day.date())] = {"changed": int(row.changed), "added": int(row.added), **{
                name: None if pd.isna(row[name]) else round(float(row[name]), 1)
                for name in ("mean_mw", "mean_abs_mw", "max_abs_mw")}}
        _write_json(path, {**journal, "model": model, "accepted_at_utc": now, "days": days})
    result = {"day": str(today.date()), "at_utc": now, "changed_days": len(accepted),
              "not_downloaded": failed, "rejected_days": [str(day.date()) for day in suspicious]}
    _write_json(marker, result)
    print(f"{model}: {result}")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["refresh", "check"])
    parser.add_argument("--model", choices=list(PUBLIC), help="default: every model")
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args(argv)
    key = os.getenv("ENTSOE_API_KEY")
    if not key:
        print("ENTSOE_API_KEY is missing.")
        return 2
    from entsoe import EntsoePandasClient
    client = EntsoePandasClient(api_key=key, timeout=60, retry_count=1, retry_delay=2)
    today = pd.Timestamp.now(tz=TZ).tz_localize(None).normalize()
    models = [args.model] if args.model else list(PUBLIC)
    if args.command == "refresh":
        for model in models:
            refresh(args.project_root, model, client, today, attempts=2, budget_seconds=360)
        return 0
    alarm, text = False, ""
    for model in models:
        _, table, failed = compare_model(args.project_root, model, client, today)
        text += report(model, table, failed) + "\n"
        alarm = alarm or bool(failed) or not material(table, model).empty
    print(text)
    if os.getenv("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as summary:
            summary.write(text)
    return int(alarm)


if __name__ == "__main__":
    raise SystemExit(main())
