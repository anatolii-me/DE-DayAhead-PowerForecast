"""Calendar features of the load model, identical to notebook 1 (cell 7).

Only the features used by the frozen model are produced. Public holidays come
from the pinned ``holidays`` package; school holidays from the saved
OpenHolidays API snapshot. Both are weighted by each federal state's share of
2024 electricity consumption (Bundesnetzagentur Monitoringbericht 2025).
"""

from __future__ import annotations

import json
from datetime import date, timedelta
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

TZ = "Europe/Berlin"
PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCHOOL_HOLIDAYS = (PROJECT_ROOT / "data/raw_data/load_model"
                   / "school_holidays_openholidays_2023-01-01_to_2027-12-31.json")

CONSUMPTION_TWH = {
    "NW": 86.94, "BY": 63.02, "BW": 52.09, "HE": 40.45, "NI": 35.58, "SN": 19.81,
    "RP": 17.97, "ST": 13.48, "BE": 12.31, "BB": 11.59, "SH": 11.22, "TH": 10.05,
    "HH": 9.91, "MV": 6.06, "SL": 5.07, "HB": 4.47,
}
STATE_WEIGHTS = {state: value / sum(CONSUMPTION_TWH.values()) for state, value in CONSUMPTION_TWH.items()}
GENERAL_SCHOOL_GROUPS = {"DE-MV-ABS"}
KNOWN_SCHOOL_GROUPS = GENERAL_SCHOOL_GROUPS | {"DE-MV-BBS"}
DAY_NAMES = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
CALENDAR_FEATURES = [
    "time_sin", "time_cos", "doy_sin", "doy_cos", "holiday_index", "school_holiday_index",
    "bridge_day_index", "is_christmas_period", *[f"is_{name}" for name in DAY_NAMES],
    "quarter_index", "workday_index",
]


class CalendarCoverageError(ValueError):
    """The saved school-holiday snapshot does not cover the requested dates."""


@lru_cache(maxsize=None)
def _state_calendar(state: str, year: int):
    import holidays
    return holidays.Germany(subdiv=state, years=[year])


def holiday_weight(day: date) -> float:
    """Consumption share of the states where ``day`` is a public holiday."""
    return sum(weight for state, weight in STATE_WEIGHTS.items()
               if day in _state_calendar(state, day.year))


def bridge_weight(day: date) -> float:
    """Friday after a Thursday holiday or Monday before a Tuesday holiday."""
    if day.weekday() == 4:
        neighbour = holiday_weight(day - timedelta(days=1))
    elif day.weekday() == 0:
        neighbour = holiday_weight(day + timedelta(days=1))
    else:
        return 0.0
    return neighbour * (1.0 - holiday_weight(day))


@lru_cache(maxsize=4)
def _school_days(path: str) -> tuple[dict[str, frozenset], frozenset]:
    entries = json.loads(Path(path).read_text(encoding="utf-8"))
    days: dict[str, set] = {state: set() for state in STATE_WEIGHTS}
    for entry in entries:
        groups = {group["code"] for group in entry.get("groups", [])}
        if groups - KNOWN_SCHOOL_GROUPS:
            raise ValueError(f"Unknown school groups: {sorted(groups - KNOWN_SCHOOL_GROUPS)}")
        if groups and not groups & GENERAL_SCHOOL_GROUPS:
            continue
        states = (list(STATE_WEIGHTS) if entry["nationwide"] else
                  [item["code"].removeprefix("DE-") for item in entry["subdivisions"]])
        if set(states) - set(STATE_WEIGHTS):
            raise ValueError(f"Unknown states in school holidays: {states}")
        for day in pd.date_range(entry["startDate"], entry["endDate"], freq="D").date:
            for state in states:
                days[state].add(day)
    # Every state has long summer holidays: a year with fewer than 30 days is
    # not covered by the snapshot and must not silently produce zeros.
    covered = None
    all_years = {day.year for values in days.values() for day in values}
    for state, values in days.items():
        years = {year for year in all_years if sum(day.year == year for day in values) >= 30}
        covered = years if covered is None else covered & years
    return {state: frozenset(values) for state, values in days.items()}, frozenset(covered or ())


def calendar_features(index_utc: pd.DatetimeIndex, school_path: Path = SCHOOL_HOLIDAYS) -> pd.DataFrame:
    """Return the frozen model's calendar features for UTC quarter-hours."""
    index_utc = pd.DatetimeIndex(index_utc)
    local = index_utc.tz_convert(TZ)
    result = pd.DataFrame(index=index_utc)
    minutes = local.hour * 60 + local.minute
    phase = 2 * np.pi * minutes / 1440
    result["time_sin"] = np.sin(phase)
    result["time_cos"] = np.cos(phase)
    result["quarter_index"] = (minutes // 15).astype("int32")
    doy = local.dayofyear
    days_in_year = 365 + local.is_leap_year.astype(int)
    doy_phase = 2 * np.pi * (doy - 1) / days_in_year
    result["doy_sin"] = np.sin(doy_phase)
    result["doy_cos"] = np.cos(doy_phase)

    dates = local.tz_localize(None).normalize()
    unique = pd.DatetimeIndex(dates.unique())
    school, covered_years = _school_days(str(school_path))
    uncovered = sorted({day.year for day in unique} - covered_years)
    if uncovered:
        raise CalendarCoverageError(
            f"School holidays are not available for {uncovered}; extend {school_path.name}.")
    holiday = {day: holiday_weight(day.date()) for day in unique}
    school_index = {day: sum(weight for state, weight in STATE_WEIGHTS.items()
                             if day.date() in school[state]) for day in unique}
    bridge = {day: bridge_weight(day.date()) for day in unique}
    result["holiday_index"] = dates.map(holiday).to_numpy(dtype=float)
    weekday = local.dayofweek
    result["workday_index"] = (weekday < 5).astype(float) * (1.0 - result["holiday_index"].to_numpy())
    result["school_holiday_index"] = dates.map(school_index).to_numpy(dtype=float)
    result["bridge_day_index"] = dates.map(bridge).to_numpy(dtype=float)
    month_day = local.month * 100 + local.day
    result["is_christmas_period"] = ((month_day >= 1224) | (month_day == 101)).astype("int8")
    for number, name in enumerate(DAY_NAMES):
        result[f"is_{name}"] = (weekday == number).astype("int8")
    return result[CALENDAR_FEATURES]
