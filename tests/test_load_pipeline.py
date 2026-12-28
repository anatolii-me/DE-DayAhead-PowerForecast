"""Daily load model: feature parity, pipeline behaviour, scheduler and dashboard.

Run in the load runtime: python -m unittest discover -s tests -p 'test_load_pipeline.py'
"""

import datetime
import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from utils import forecast_schedule
from utils.load import daily, data
from utils.load import dashboard as load_dashboard
from utils.load.calendar import CALENDAR_FEATURES, calendar_features
from utils.load.features import WEATHER_FEATURES, delivery_grid, weather_features

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests/fixtures/load_v4_feature_rows.parquet"
TZ = "Europe/Berlin"


def local_days(index):
    return index.tz_convert(TZ).tz_localize(None).normalize()


class FeatureParityTest(unittest.TestCase):
    """Production features must equal the research dataset used for the holdout."""

    @classmethod
    def setUpClass(cls):
        cls.expected = pd.read_parquet(FIXTURE)
        cls.selection = json.loads((ROOT / data.PUBLIC / "frozen_selection.json").read_text())
        cls.history = pd.read_parquet(ROOT / data.HISTORY_WEATHER)

    def test_features_match_notebook_dataset(self):
        features = self.selection["features"]
        self.assertEqual(set(features), set(CALENDAR_FEATURES + WEATHER_FEATURES))
        parts = []
        for day in local_days(self.expected.index).unique():
            run = day - pd.DateOffset(days=1)
            raw = self.history.loc[pd.to_datetime(self.history.datetime_run_utc, utc=True).eq(run.tz_localize("UTC"))]
            parts.append(weather_features(raw, run))
        built = calendar_features(self.expected.index).join(pd.concat(parts)[WEATHER_FEATURES])
        np.testing.assert_allclose(built[features].to_numpy(float), self.expected[features].to_numpy(float),
                                   rtol=0, atol=1e-12)
        self.assertEqual(built[features].dtypes.to_dict(), self.expected[features].dtypes.to_dict())

    def test_dst_days_have_92_and_100_quarter_hours(self):
        self.assertEqual(len(delivery_grid("2025-03-30")), 92)
        self.assertEqual(len(delivery_grid("2025-10-26")), 100)

    def test_calendar_special_days(self):
        frame = calendar_features(delivery_grid("2026-05-15"))  # Friday after Ascension Day
        self.assertAlmostEqual(frame.bridge_day_index.iloc[0], 1.0)
        frame = calendar_features(delivery_grid("2025-12-25"))
        self.assertAlmostEqual(frame.holiday_index.iloc[0], 1.0)
        self.assertEqual(frame.is_christmas_period.iloc[0], 1)
        self.assertEqual(frame.workday_index.iloc[0], 0.0)

    def test_incomplete_weather_run_is_rejected(self):
        run = pd.Timestamp("2026-11-10")
        raw = self.history.loc[pd.to_datetime(self.history.datetime_run_utc, utc=True).eq(run.tz_localize("UTC"))]
        with self.assertRaisesRegex(ValueError, "all 20 points"):
            weather_features(raw.loc[raw.point_id.ne(7)], run)
        broken = raw.copy()
        broken.loc[broken.index[5], "temperature_2m"] = np.nan
        with self.assertRaisesRegex(ValueError, "Missing weather values"):
            weather_features(broken, run)


class SyntheticSources:
    """Fast stand-ins for ENTSO-E and Open-Meteo with a learnable load signal."""

    def __init__(self, first, last):
        index = pd.date_range(first.tz_localize(TZ), (last + pd.DateOffset(days=1)).tz_localize(TZ),
                              freq="15min", inclusive="left").tz_convert("UTC")
        rng = np.random.default_rng(0)
        self.weather = pd.DataFrame(rng.normal(10, 5, (len(index), len(WEATHER_FEATURES))).astype("float32"),
                                    index=index, columns=WEATHER_FEATURES)
        hour = index.tz_convert(TZ).hour
        self.load = pd.Series(50000 + 8000 * np.sin(hour / 24 * 2 * np.pi) - 300 * self.weather.temp_1.to_numpy(),
                              index=index, name="load_act")
        self.missing_weather: set[pd.Timestamp] = set()

    def refresh_weather(self, root, first_day, last_day, events, *, update=True, fetch=None):
        days = local_days(self.weather.index)
        keep = (days >= first_day) & (days <= last_day) & ~days.isin(list(self.missing_weather))
        return self.weather.loc[keep]

    def client(self, upto):
        load = self.load

        class Client:
            def query_load(self, area, start, end):
                stop = min(end.tz_convert("UTC"), upto)
                return load.loc[start.tz_convert("UTC"):stop - pd.Timedelta("1min")].rename("Actual Load").to_frame()
        return Client()


class PipelineTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.root = self.tmp / "project"
        public = self.root / data.PUBLIC
        public.mkdir(parents=True)
        selection = json.loads((ROOT / data.PUBLIC / "frozen_selection.json").read_text())
        selection["train_days"] = 21
        selection["regressor_params"] = {**selection["regressor_params"], "n_estimators": 15}
        (public / "frozen_selection.json").write_text(json.dumps(selection))
        self.first_new = pd.Timestamp("2026-11-18")
        self.sources = SyntheticSources(pd.Timestamp("2026-10-01"), pd.Timestamp("2026-12-31"))
        history_end = self.first_new.tz_localize(TZ).tz_convert("UTC")
        data.save_parquet(self.sources.load.loc[:history_end - pd.Timedelta("1min")].to_frame(),
                          public / "source_cache/load_actual.parquet")
        seed_days = local_days(self.sources.load.index)
        seed = self.sources.load.loc[(seed_days >= pd.Timestamp("2026-11-10")) & (seed_days < self.first_new)]
        pd.DataFrame({"target_time": seed.index.astype(str), "prediction": seed.to_numpy() + 100.0,
                      "actual": seed.to_numpy(), "day": [str(d.date()) for d in local_days(seed.index)],
                      "provenance": "holdout_oof"}).to_parquet(public / "predictions.parquet")
        self.public = public
        patches = [mock.patch.object(daily, "refresh_weather", self.sources.refresh_weather),
                   mock.patch.object(daily, "FIRST_NEW_DAY", self.first_new),
                   mock.patch.object(data, "FIRST_NEW_DAY", self.first_new),
                   mock.patch.object(data.time, "sleep", lambda seconds: None)]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def run_day(self, day, *, backtest=True):
        clock_time = (pd.Timestamp(day) + pd.Timedelta(hours=10)).tz_localize(TZ).tz_convert("UTC")
        with mock.patch.object(data, "_entsoe_client", lambda: self.sources.client(clock_time)):
            status = daily.run(self.root, clock=lambda: clock_time, simulation=True)
            if backtest:
                daily.run(self.root, update=False, clock=lambda: clock_time, simulation=True, backtest=True)
        return status

    def test_first_run_backfills_history_and_issues_tomorrow(self):
        status = self.run_day("2026-11-25")
        self.assertEqual(status["forecast_status"], "issued")
        self.assertEqual(status["fit_mode"], "fresh")
        predictions = pd.read_parquet(self.public / "predictions.parquet")
        self.assertEqual(sorted(predictions.loc[predictions.provenance.eq("reconstructed"), "day"].unique()),
                         [str(d.date()) for d in pd.date_range("2026-11-18", "2026-11-24")])
        self.assertTrue(predictions.actual.notna().all())
        pending = pd.read_parquet(self.public / "pending_predictions.parquet")
        forward = pd.read_parquet(self.public / "day_ahead_predictions.parquet")
        self.assertTrue(pd.DatetimeIndex(pd.to_datetime(pending.target_time, utc=True)).equals(delivery_grid("2026-11-25")))
        self.assertTrue(pd.DatetimeIndex(pd.to_datetime(forward.target_time, utc=True)).equals(delivery_grid("2026-11-26")))
        # The window ends at D-1 midnight and spans train_days local days.
        self.assertEqual(pd.Timestamp(forward.training_end_exclusive_utc.iloc[0]),
                         pd.Timestamp("2026-11-25").tz_localize(TZ).tz_convert("UTC"))
        # History, today and tomorrow form one gap-free chronological line.
        frame = load_dashboard.load_predictions(self.root)
        line = frame.prediction_mw.dropna()
        now = pd.Timestamp("2026-11-25 10:00", tz=TZ)
        forward_frame = load_dashboard.load_forward(self.root, now=now, allow_simulation=True)
        combined = forward_frame.prediction_mw.combine_first(line)
        expected = pd.date_range(line.index.min(), forward_frame.index.max(), freq="15min")
        self.assertTrue(combined.index.equals(expected))
        self.assertEqual(json.loads((self.public / "run_logs/2026-11-25_recovery.json").read_text())["result"],
                         "reconstructed")

    def test_next_day_uses_issued_forecast_and_keeps_history(self):
        self.run_day("2026-11-25")
        before = pd.read_parquet(self.public / "predictions.parquet")
        issued = pd.read_parquet(self.public / "issued/2026-11-26.parquet")
        self.run_day("2026-11-27")
        after = pd.read_parquet(self.public / "predictions.parquet")
        kept = after.merge(before, on="target_time", suffixes=("", "_before"))
        np.testing.assert_array_equal(kept.prediction, kept.prediction_before)
        day = after.loc[after.day.eq("2026-11-26")]
        self.assertTrue(day.provenance.eq("reconstructed").all())  # simulation forecasts are not "live"
        np.testing.assert_allclose(day.prediction.to_numpy(), issued.prediction.to_numpy())
        self.assertIn("2026-11-25", set(after.day))

    def test_reuses_saved_model_when_load_data_lag(self):
        self.run_day("2026-11-25", backtest=False)
        clock_time = pd.Timestamp("2026-11-26 10:00", tz=TZ).tz_convert("UTC")
        stale = pd.Timestamp("2026-11-24").tz_localize(TZ).tz_convert("UTC")  # D-2 incomplete
        with mock.patch.object(data, "_entsoe_client", lambda: self.sources.client(stale)):
            status = daily.run(self.root, clock=lambda: clock_time, simulation=True)
        self.assertEqual(status["forecast_status"], "issued")
        self.assertEqual(status["fit_mode"], "reused")
        self.assertEqual(status["model_age_days"], 1)

    def test_missing_weather_withholds_forecast(self):
        self.sources.missing_weather.add(pd.Timestamp("2026-11-26"))
        status = self.run_day("2026-11-25", backtest=False)
        self.assertEqual(status["forecast_status"], "weather_unavailable")
        self.assertFalse((self.public / "issued/2026-11-26.parquet").exists())

    def test_gate_closure(self):
        clock_time = pd.Timestamp("2026-11-25 12:05", tz=TZ).tz_convert("UTC")
        with mock.patch.object(data, "_entsoe_client", lambda: self.sources.client(clock_time)):
            status = daily.run(self.root, clock=lambda: clock_time, simulation=True)
        self.assertEqual(status["forecast_status"], "fit_failed")
        self.assertIn("gate closed", status["failure_reason"])


class DevelopmentPeriodTest(unittest.TestCase):
    def test_development_days_are_excluded_from_clean_holdout(self):
        from utils.load.seed_history import seed
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for path in (data.PUBLIC / "predictions.parquet", data.HISTORY_LOAD):
                (root / path).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT / path, root / path)
            history = pd.read_parquet(root / data.PUBLIC / "predictions.parquet")
            history.loc[history.provenance.ne("development")].to_parquet(root / data.PUBLIC / "predictions.parquet")
            before = load_dashboard.metric_windows(load_dashboard.load_predictions(root))
            before = before.set_index(["window", "metric"]).value
            index = delivery_grid("2026-05-13").append(delivery_grid("2026-05-14"))
            dev = pd.DataFrame({"prediction": 1.0, "actual": 2.0}, index=index)  # absurdly bad on purpose
            dev.to_parquet(root / "dev.parquet")
            seed(root, root / "dev.parquet")
            frame = load_dashboard.load_predictions(root)
            start, end = load_dashboard.development_period(frame)
            self.assertEqual(start, pd.Timestamp("2026-05-13", tz=TZ))
            self.assertEqual(end, pd.Timestamp("2026-05-15", tz=TZ))
            metrics = load_dashboard.metric_windows(frame).set_index(["window", "metric"]).value
            # The absurd development rows count in All history, never in the clean holdout.
            self.assertGreater(metrics[("All history", "MAE (MW)")], metrics[("Clean holdout", "MAE (MW)")])
            self.assertAlmostEqual(metrics[("Clean holdout", "MAE (MW)")], before[("Clean holdout", "MAE (MW)")])
            seed(root, root / "dev.parquet")  # idempotent: existing rows win
            history = pd.read_parquet(root / data.PUBLIC / "predictions.parquet")
            self.assertFalse(history.target_time.duplicated().any())


class SourceRefreshTest(unittest.TestCase):
    def test_partial_response_never_erases_cached_values(self):
        index = delivery_grid("2026-11-20")
        cached = pd.DataFrame({"load_act": np.full(len(index), 50000.0)}, index=index)
        fresh = pd.Series(np.full(10, 51000.0), index=index[:10])
        merged = data.merge_load(cached, fresh)
        self.assertEqual(len(merged), len(index))
        self.assertTrue(merged.load_act.iloc[:10].eq(51000).all() and merged.load_act.iloc[10:].eq(50000).all())

    def test_missing_runs_are_fetched_and_cached(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for path in (data.HISTORY_WEATHER, data.POINTS_FILE):
                (root / path).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT / path, root / path)
            history = pd.read_parquet(ROOT / data.HISTORY_WEATHER)
            calls = []

            def fetch(run, points):
                calls.append(str(run.date()))
                self.assertEqual(len(points), 20)
                return history.loc[pd.to_datetime(history.datetime_run_utc, utc=True).eq(run.tz_localize("UTC"))]

            first = pd.Timestamp("2026-11-15")
            with mock.patch.object(data, "FIRST_NEW_DAY", first), \
                    mock.patch.object(data, "_history_runs", lambda r: history.iloc[:0]):
                events = []
                frame = data.refresh_weather(root, first, pd.Timestamp("2026-11-17"), events, fetch=fetch)
                self.assertEqual(calls, ["2026-11-14", "2026-11-15", "2026-11-16"])
                self.assertEqual(len(frame), 3 * 96)
                again = data.refresh_weather(root, first, pd.Timestamp("2026-11-18"), [], fetch=fetch)
                self.assertEqual(calls[-1], "2026-11-17")  # only the new run is requested
                self.assertEqual(len(again), 3 * 96)  # the run of 17 Nov does not exist: skipped


class ScheduleTest(unittest.TestCase):
    def test_due_until_published_and_recovered(self):
        with tempfile.TemporaryDirectory() as tmp:
            public = Path(tmp)
            now = datetime.datetime(2026, 11, 25, 8, 0, tzinfo=datetime.timezone.utc)
            self.assertTrue(forecast_schedule.is_due(public, now))
            (public / "issued").mkdir()
            (public / "issued/2026-11-26.parquet").write_bytes(b"x")
            (public / "status.json").write_text(json.dumps(
                {"forecast_day": "2026-11-26", "forecast_status": "issued", "fit_mode": "fresh"}))
            self.assertTrue(forecast_schedule.is_due(public, now))  # history not yet extended
            (public / "run_logs").mkdir()
            (public / "run_logs/2026-11-25_recovery.json").write_text(json.dumps({"result": "reconstructed"}))
            self.assertFalse(forecast_schedule.is_due(public, now))
            self.assertFalse(forecast_schedule.is_due(public, now.replace(hour=4)))  # before 05 UTC
            self.assertIsNone(forecast_schedule.report(public, now.replace(hour=10, minute=40)))

    def test_every_workflow_model_has_a_folder(self):
        workflow = (ROOT / ".github/workflows/offshore-daily.yml").read_text()
        for model in forecast_schedule.MODELS:
            self.assertIn(f"model: {model}", workflow)


@unittest.skipUnless(shutil.which("git") and shutil.which("bash"), "git and bash are required")
class CommitScriptTest(unittest.TestCase):
    """Two model jobs push to main concurrently without touching each other's files."""

    def git(self, cwd, *args):
        env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t",
               "GIT_COMMITTER_EMAIL": "t@t"}
        return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True, env=env).stdout

    def test_parallel_model_commits(self):
        script = ROOT / ".github/scripts/commit_model_artifacts.sh"
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            self.git(tmp, "init", "-q", "--bare", "-b", "main", "remote.git")
            self.git(tmp, "clone", "-q", "remote.git", "seed")
            seed = tmp / "seed"
            (seed / "dashboard_data/load").mkdir(parents=True)
            (seed / "dashboard_data/status.json").write_text("1")
            (seed / "dashboard_data/load/status.json").write_text("1")
            self.git(seed, "add", ".")
            self.git(seed, "commit", "-qm", "init")
            self.git(seed, "push", "-q", "origin", "main")
            for name in ("offshore", "load"):
                self.git(tmp, "clone", "-q", "remote.git", name)
            (tmp / "offshore/dashboard_data/status.json").write_text("offshore")
            (tmp / "load/dashboard_data/load/status.json").write_text("load")
            env = {**os.environ, "ENTSOE_API_KEY": "", "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t"}
            for name, paths in (("offshore", "dashboard_data :(exclude)dashboard_data/load"),
                                ("load", "dashboard_data/load")):
                subprocess.run(["bash", str(script), f"update {name}"], cwd=tmp / name, check=True,
                               capture_output=True, env={**env, "PATHS": paths})
            self.git(seed, "pull", "-q")
            self.assertEqual((seed / "dashboard_data/status.json").read_text(), "offshore")
            self.assertEqual((seed / "dashboard_data/load/status.json").read_text(), "load")


if __name__ == "__main__":
    unittest.main()
