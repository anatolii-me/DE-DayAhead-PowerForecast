# Day-Ahead Power and Price Forecasting for the DE-LU Bidding Zone

Day-ahead forecasts for the Germany–Luxembourg (DE-LU) electricity bidding zone at 15-minute resolution. Offshore wind generation and electricity load are forecast every day; solar, onshore wind and day-ahead prices are next.

**[Explore the dashboard](https://de-dayahead-powerforecast.streamlit.app/)**

## Current results

Both deployed models use XGBoost. They are scored on the same untouched holdout, from 15 May 2026 to the latest day with published actuals (17 December 2026), the dashboard shows the up-to-date figures.

| Forecast | nMAE ↓ | nRMSE ↓ | P90 error ↓ | R² ↑ |
| --- | ---: | ---: | ---: | ---: |
| Electricity load | **2.77%** | **3.50%** | **3,050 MW** | **0.952** |
| Offshore wind | **6.34%** | **9.09%** | **1,712 MW** | **0.772** |
| Solar generation | In development | In development | In development | In development |
| Onshore wind | In development | In development | In development | In development |
| Day-ahead prices | In development | In development | In development | In development |

- **Load:** nMAE and nRMSE are divided by the mean actual load over the holdout.
- **Offshore wind:** nMAE and nRMSE are in percentage points of capacity factor.

The offshore model predicts **capacity factor** (generation divided by installed capacity), so it keeps working as the wind fleet grows. The dashboard converts it back to MW with the installed capacity for each interval. The other generation models will use the same approach.

## Data and forecasting approach

- **Weather:** hourly ECMWF IFS forecasts from the Open-Meteo Single Runs API, at 14 North Sea and Baltic Sea points for offshore and 20 land points across Germany for load. For delivery day D, only the **00:00 UTC run of D−1** is used, so the model sees exactly what was available before the auction.
- **Targets and capacity:** actual generation and load come from ENTSO-E (`DE_LU`). Monthly installed offshore capacity comes from Energy-Charts. Actuals are never used as inputs for the interval being predicted.
- **15-minute features:** hourly weather is interpolated to the 15-minute grid within a single forecast run and location. Wind direction is converted to vector components first; wind-power proxies and turbine operating flags are calculated afterwards.
- **Training:** for each delivery day D the model is refitted on the preceding 365 days, ending with D−2. All experiments use chronological splits.

ENTSO-E's own generation forecasts are not used as inputs: historical downloads may contain revised versions that were not available before the auction.

## What the offshore research found

- **Per-location weather matters.** A wind-power proxy for each of the 14 points beat regional averages, and the chosen feature set matched or beat much larger ones.
- **Interpolation helps.** The first dataset simply repeated each hourly value four times. Shape-preserving cubic interpolation (PCHIP) gave the best balance of accuracy and feature count in chronological validation.
- **A 365-day window with daily refits works best.** Shorter windows and less frequent refits were generally worse.
- **XGBoost was the most consistent model.** LightGBM led parts of development and CatBoost led the first short holdout, but on a later 114-day comparison tuned XGBoost had the lowest mean daily MAE and beat its own L2 baseline. High capacity factors remain the weakest range, partly because they are rare.
- **More complexity did not automatically help.** Ridge regression and a small neural network lagged behind the tree models. Extra features and alternative losses were kept only if they held up in chronological evaluation.

## Pipeline

A GitHub Actions workflow (`offshore-daily.yml`) runs every day and combines ECMWF forecasts, ENTSO-E actuals and Energy-Charts capacity. Each model is a separate matrix job with its own runner, output folder and commit, so one failing model does not block the others. To add a model, add a matrix entry and its folder in `utils/forecast_schedule.py`. The workflow filename stays as is because an external cron-job.org dispatcher calls it.

Historical scores on the dashboard use the currently available ENTSO-E data, which may include later corrections. Issued forecasts are never overwritten.

### Data as of the forecast day

ENTSO-E replaces provisional actuals about three months later: September 2026 load changed by up to 5 GW on 10 December 2026. Once a day, before the forecast, each model job therefore re-downloads the ENTSO-E actuals of its whole training window. A revision is used from the day it is first published and logged in `revisions/`; whatever ENTSO-E does not return keeps its last cached value. Saved forecasts are never recomputed with later revisions, only their scores follow the current actuals. This rule was introduced on 28 December 2026, so earlier forecasts were recomputed once with the September 2026 revision, each from the day it could have been known:

| Model | Revision published (UTC) | Recomputed delivery days |
|---|---|---|
| Load | 10 December, 11:01 | 12 to 29 December |
| Offshore, 50Hertz part | 15 October, 07:38 to 07:46 | 17 October to 10 December |
| Offshore, both parts (TenneT added) | 10 December, 04:06 | 11 to 29 December |

Forecasts that had been issued live are marked `reconstructed` there. The publication dates of the smaller offshore revisions for April to August and October 2026 are unknown, so no earlier forecast uses them. `data-integrity.yml` controls the caches every Sunday and turns red if they differ from ENTSO-E.

Backtest and holdout forecasts up to 17 November 2026 were trained on data downloaded in one go, where most of the recent months had already been revised. Their scores may be slightly optimistic compared with live operation.

### Weather collection

`utils/weather.py` handles Single Runs requests, parsing and delivery windows. `fetch_offshore_weather(...)` returns the 14 sea points used by the offshore model.

```python
from utils.germany_grid_map import generate_germany_grid
from utils.weather import fetch_load_weather, fetch_weather_singleruns

points = generate_germany_grid(
    n_points=20,
    states_url=(PROJECT_ROOT / "utils/germany_states_low.geojson").as_uri(),
)
load_weather = fetch_load_weather("2026-01-01", "2026-01-01", points=points)

# Any other variable set, e.g. for solar or onshore wind
solar_weather = fetch_weather_singleruns(
    "2026-01-01", "2026-01-01", points=points,
    variables=["shortwave_radiation", "temperature_2m"], cell_selection="land",
)
```

- Dates are **run dates** (inclusive), not delivery dates: the example returns the forecast for 2 January (Europe/Berlin) plus one hour of buffer on each side.
- Rows are keyed by `(point_id, datetime_run_utc, datetime_utc)`. Keep the run column when joining or interpolating.
- The load profile returns `temperature_2m` (°C), `wind_speed_10m` (m/s), `shortwave_radiation` (W/m², mean over the preceding hour) and `cloud_cover` (%). See the [Open-Meteo docs](https://open-meteo.com/en/docs/ecmwf-api).
- Incomplete or non-finite runs raise an error by default; pass `errors="skip"` to allow gaps with a warning. The offshore pipeline instead validates all 14 points and retries in two smaller batches.

### Offshore model

The code lives in `utils/offshore/` (`daily`, `day_ahead`, `dashboard`, `simulation`, `final_data`, `final_features`, `final_evaluation`, `final_baselines`, `final_plot`, `cf_diagnostics`, `points`). Run the daily pipeline with:

```bash
python -m utils.offshore.daily
```

- The model is refitted every day on the available days of the 365-day window ending with D−2. Days without published generation or a complete weather run are dropped, and the window is not extended backwards.
- If D−2 itself is missing, the pipeline still refits and retries until 11:30 in case D−2 is published. With fewer than 180 complete days the last saved model is reused.
- Published forecasts are never recalculated when missing data arrive later.

### Load model

`utils/load/` runs the model selected in notebook 4 (XGBoost HPO trial 43; parameters and feature order in `dashboard_data/load/frozen_selection.json`). It follows the same schedule as offshore: one fit per day D on the 365 days ending with D−2, using the 00:00 UTC run of D−1 on the 20-point land grid.

- Features are rebuilt from raw data on every run and match research dataset v4 exactly (checked by `tests/test_load_pipeline.py`). History up to 17 November 2026 comes from `data/`; newer data is cached in `dashboard_data/load/source_cache/`.
- Dashboard history starts with the notebook 4 holdout (15 May – 17 November 2026) and is backfilled up to today.
- If D−2 load is not published yet, the last saved model is reused. Without the current weather run, no forecast is issued.

```bash
python -m utils.load.daily
```

### Environments and tests

Use Python 3.13 and install the requirements for your task:

| Task | Requirements | Entry point |
| --- | --- | --- |
| Dashboard | `requirements-dashboard.txt` | `streamlit run dashboard.py` |
| Offshore forecast | `requirements-offshore-final.txt` | `python -m utils.offshore.daily` |
| Load forecast | `requirements-load-final.txt` | `python -m utils.load.daily` |
| Load data preparation | `requirements-load.txt` | `notebooks/research_load_model/1_data_preparation.ipynb` |
| All research notebooks and tests | `requirements-research.txt` | |

Run the tests with:

```bash
python -m unittest discover -s tests -p 'test*.py' -q
```

Some older offshore tests need local research results in `results/`. CI runs the self-contained dashboard, weather, pipeline and load-notebook tests. The **Dashboard checks** workflow can also be started manually on any branch.

### Local simulation

You can run downloads, refits and forecasts in a local sandbox without touching production data:

```bash
# Fresh simulation
python -m utils.offshore.simulation --output results/simulations/my-run

# Replay a specific day
python -m utils.offshore.simulation --issue-day 2026-11-09 --output results/simulations/replay

# Open the results in a local dashboard
python -m utils.offshore.simulation --preview results/simulations/my-run

# Run all models (offshore, then load) in one sandbox
python -m utils.simulation --output results/simulations/all-models
python -m utils.simulation --preview results/simulations/all-models
```

The **Developer simulation** workflow does the same on GitHub Actions and uploads the sandbox with dashboard screenshots.

`ENTSOE_API_KEY` is read from the local environment or the GitHub Actions secret. `.env` files are ignored by Git.

## Roadmap

| Model | Data design | Data collection | Feature engineering | Model tuning |
| --- | --- | --- | --- | --- |
| Offshore wind | Done | Done | Done | Done, forecast live |
| Electricity load | Done | Done | Done | Done, forecast live |
| Solar generation | Planned | Planned | Planned | Planned |
| Onshore wind | Planned | Planned | Planned | Planned |
| Day-ahead prices | Planned | Planned | Planned | Planned |

The price model comes last. It will forecast the DE-LU day-ahead price in EUR/MWh, using the generation and load forecasts as inputs. For training, those inputs must be out-of-sample predictions.

## Research notebooks

- [Offshore wind](notebooks/research_wind_offshore_model/): data preparation, interpolation, baselines, feature selection, training window and refit schedule, loss and hyperparameter tuning, final holdout comparison.
- [Electricity load](notebooks/research_load_model/): data preparation, calendar and weather feature selection, hyperparameter tuning, final holdout.
