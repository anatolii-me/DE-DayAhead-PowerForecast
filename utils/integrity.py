"""Weekly check that cached ENTSO-E actuals still match the published values.

The daily jobs re-request only the last seven days, so an older revision stays
invisible to them. September 2026 load was replaced months later, for example.

    python -m utils.integrity check               # compare only, write nothing
    python -m utils.integrity apply --model load  # accept revisions and refit

``check`` exits with 1 when a day changed materially or could not be checked.
``apply`` updates the load cache, refits every retrospective forecast whose
training window contains a changed day, and keeps all issued forecasts.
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
ATTEMPTS = 4
CHANGED_MW = 1.0  # smaller differences are rounding
# Mean absolute change of a day (MW) from which the check raises an alarm.
MATERIAL_MW = {"load": 100.0, "offshore": 50.0}
# Retrospective rows of the load history. Issued forecasts are never refitted.
REFITTED = ("holdout_oof", "reconstructed")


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


def download(client, model: str, first: pd.Timestamp, last: pd.Timestamp) -> tuple[pd.Series, list[str]]:
    """Published values for local days first..last and the periods that failed."""
    parts, failed = [], []
    start = first
    while start <= last:
        stop = min(start + pd.offsets.MonthBegin(1), last + pd.DateOffset(days=1))
        for attempt in range(1, ATTEMPTS + 1):
            try:
                parts.append(query(client, model, start.tz_localize(TZ), stop.tz_localize(TZ)))
                break
            except Exception as exc:  # messages may contain credential-bearing URLs
                print(f"{model} {start.date()}: attempt {attempt} failed ({type(exc).__name__})", flush=True)
                if attempt == ATTEMPTS:
                    failed.append(f"{start.date()} to {(stop - pd.DateOffset(days=1)).date()}")
                else:
                    time.sleep(20 * attempt)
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


def check_model(root: Path, model: str, client, today: pd.Timestamp):
    first = today - pd.DateOffset(days=CHECK_DAYS)
    if model == "offshore":
        # Earlier days belong to the hash-locked research dataset.
        from utils.offshore.final_data import FIRST_NEW_DAY
        first = max(first, FIRST_NEW_DAY)
    # Newer days are still being completed by the daily job.
    fresh, failed = download(client, model, first, today - pd.DateOffset(days=2))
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
        if model == "load":
            lines += ["", "To accept the new values, run this workflow manually with **apply**."]
    return "\n".join(lines) + "\n"


# -------------------------------------------------------------------- load repair
def days_to_refit(history: pd.DataFrame, changed: pd.DatetimeIndex, selection: dict) -> list[pd.Timestamp]:
    """Retrospective delivery days trained on at least one changed day."""
    rows = history.loc[history.provenance.isin(REFITTED), "day"].unique()
    result = []
    for day in sorted(pd.Timestamp(value) for value in rows):
        stop = day - pd.DateOffset(days=int(selection["gap_days"]))
        start = stop - pd.DateOffset(days=int(selection["train_days"]))
        if ((changed >= start) & (changed < stop)).any():
            result.append(day)
    return result


def _scores(history: pd.DataFrame, days: list[pd.Timestamp]) -> dict:
    rows = history.loc[history.day.isin([str(day.date()) for day in days])].dropna(subset=["actual", "prediction"])
    error = rows.prediction - rows.actual
    return {"mae_mw": round(float(error.abs().mean()), 1), "bias_mw": round(float(error.mean()), 1)}


def apply_load(root: Path, fresh: pd.Series, table: pd.DataFrame, today: pd.Timestamp) -> dict:
    """Accept published revisions, then refit and rescore what depended on them."""
    from utils.load import daily, model as load_model
    from utils.load.data import PUBLIC, assemble_dataset, merge_load, save_parquet

    public = root / PUBLIC
    selection = json.loads((public / "frozen_selection.json").read_text(encoding="utf-8"))
    path = public / "predictions.parquet"
    history = pd.read_parquet(path)
    changed = pd.DatetimeIndex(material(table, "load").index)
    targets = days_to_refit(history, changed, selection)
    load = merge_load(read_cache(root, "load").to_frame("load_act"), fresh)

    refitted = history.copy()
    if targets:
        first = targets[0] - pd.DateOffset(days=int(selection["train_days"]) + 2)
        weather = daily.refresh_weather(root, first, targets[-1], [], update=False)
        dataset, _ = assemble_dataset(weather, load, first, targets[-1], selection["features"])
        for day in targets:
            rows = refitted.day.eq(str(day.date()))
            if refitted.loc[rows, "provenance"].eq("reconstructed").all():
                prediction = daily._reconstruct(public, dataset, day, selection).prediction.to_numpy()
            else:
                features = load_model.target_features(dataset, day, selection)
                fitted, _ = load_model.fit(dataset, day, selection)
                prediction = load_model.predict(fitted, features, selection)
            refitted.loc[rows, "prediction"] = prediction
            print(f"Refitted {day.date()}", flush=True)
    labels = load.load_act.reindex(pd.DatetimeIndex(pd.to_datetime(refitted.target_time, utc=True))).to_numpy(float)
    refitted["actual"] = np.where(np.isfinite(labels), labels, refitted.actual.astype(float))

    # Publish only after every refit succeeded.
    save_parquet(load, public / "source_cache/load_actual.parquet")
    save_parquet(refitted, path)
    record = {
        "applied_at_utc": str(pd.Timestamp.now(tz="UTC")),
        "changed_days": [str(day.date()) for day in table.index],
        "changed_intervals": int(table.changed.sum() + table.added.sum()),
        "refitted_days": [str(day.date()) for day in targets],
        "before": _scores(history, targets) if targets else None,
        "after": _scores(refitted, targets) if targets else None,
    }
    daily._write_json(public / "revisions" / f"{today.date()}.json", record)
    return record


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["check", "apply"])
    parser.add_argument("--model", choices=["load", "offshore"], help="default: every model")
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args(argv)
    if args.command == "apply" and args.model != "load":
        parser.error("apply supports only --model load")
    key = os.getenv("ENTSOE_API_KEY")
    if not key:
        print("ENTSOE_API_KEY is missing.")
        return 2
    from entsoe import EntsoePandasClient
    client = EntsoePandasClient(api_key=key, timeout=90, retry_count=1, retry_delay=2)
    today = pd.Timestamp.now(tz=TZ).tz_localize(None).normalize()
    alarm, text = False, ""
    for model in [args.model] if args.model else list(MATERIAL_MW):
        fresh, table, failed = check_model(args.project_root, model, client, today)
        text += report(model, table, failed) + "\n"
        alarm = alarm or bool(failed) or not material(table, model).empty
        if args.command == "apply":
            if failed:
                print(text + "Nothing was changed: the download is incomplete.")
                return 1
            if table.empty:
                text += "Nothing to apply.\n"
            else:
                record = apply_load(args.project_root, fresh, table, today)
                text += (f"Applied. Refitted {len(record['refitted_days'])} days; "
                         f"before {record['before']}, after {record['after']}.\n")
            alarm = False
    print(text)
    if os.getenv("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as summary:
            summary.write(text)
    return int(alarm)


if __name__ == "__main__":
    raise SystemExit(main())
