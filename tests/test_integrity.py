"""Weekly data-integrity check: comparison, download and load repair."""

import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from test_load_pipeline import ROOT, TZ, SyntheticSources, local_days
from utils import integrity
from utils.load import daily, data
from utils.load.features import delivery_grid


class CompareTest(unittest.TestCase):
    def setUp(self):
        index = delivery_grid("2026-09-01").append(delivery_grid("2026-09-02"))
        self.cached = pd.Series(50000.0, index=index)

    def test_identical_and_rounding_differences_are_ignored(self):
        self.assertTrue(integrity.compare(self.cached, self.cached + 0.5).empty)

    def test_revised_day_is_reported_and_material(self):
        fresh = self.cached.copy()
        fresh.iloc[96:] += 400
        fresh.iloc[0] += 50  # one small change must not raise an alarm
        table = integrity.compare(self.cached, fresh)
        self.assertEqual(table.changed.tolist(), [1, 96])
        self.assertEqual(integrity.material(table, "load").index.tolist(), [pd.Timestamp("2026-09-02")])

    def test_gap_in_cache_counts_and_missing_response_does_not(self):
        table = integrity.compare(self.cached.iloc[1:], self.cached.iloc[:96])
        self.assertEqual(table.added.tolist(), [1])
        self.assertEqual(len(integrity.material(table, "load")), 1)


class DownloadTest(unittest.TestCase):
    def test_retries_and_reports_failed_months(self):
        calls = []

        def query(client, model, start, end):
            calls.append(start)
            if start.month == 10 or len(calls) == 1:
                raise RuntimeError("url with secret")
            return pd.Series(1.0, index=pd.date_range(start, end, freq="D", inclusive="left").tz_convert("UTC"))
        with mock.patch.object(integrity, "query", query), mock.patch.object(integrity.time, "sleep"):
            fresh, failed = integrity.download(None, "load", pd.Timestamp("2026-09-10"), pd.Timestamp("2026-11-05"))
        self.assertEqual(failed, ["2026-10-01 to 2026-10-31"])
        self.assertEqual(sorted(set(fresh.index.tz_convert(TZ).month)), [9, 11])
        self.assertEqual(local_days(fresh.index).max(), pd.Timestamp("2026-11-05"))


class ApplyLoadTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root, True)
        self.public = self.root / data.PUBLIC
        self.public.mkdir(parents=True)
        selection = json.loads((ROOT / data.PUBLIC / "frozen_selection.json").read_text())
        selection["train_days"] = 21
        selection["regressor_params"] = {**selection["regressor_params"], "n_estimators": 15}
        (self.public / "frozen_selection.json").write_text(json.dumps(selection))
        sources = SyntheticSources(pd.Timestamp("2026-10-01"), pd.Timestamp("2026-12-05"))
        self.load = sources.load
        data.save_parquet(self.load.to_frame(), self.public / "source_cache/load_actual.parquet")
        kinds = {"2026-11-09": "holdout_oof", "2026-11-10": "holdout_oof", "2026-11-11": "holdout_oof",
                 "2026-11-20": "reconstructed", "2026-11-21": "issued_live", "2026-12-03": "reconstructed"}
        rows = []
        for day, kind in kinds.items():
            index = delivery_grid(day)
            rows.append(pd.DataFrame({"target_time": index.astype(str), "prediction": 1.0,
                                      "actual": self.load.reindex(index).to_numpy(), "day": day, "provenance": kind}))
        self.history = pd.concat(rows, ignore_index=True)
        data.save_parquet(self.history, self.public / "predictions.parquet")
        patch = mock.patch.object(daily, "refresh_weather", sources.refresh_weather)
        patch.start()
        self.addCleanup(patch.stop)
        self.fresh = self.load.copy()
        self.fresh.loc[delivery_grid("2026-11-09")] += 1000

    def test_only_dependent_retrospective_days_are_refitted(self):
        table = integrity.compare(self.load, self.fresh)
        record = integrity.apply_load(self.root, self.fresh, table, pd.Timestamp("2026-12-06"))
        # 10 Nov trains through 8 Nov; 3 Dec starts its 21 days on 11 Nov.
        self.assertEqual(record["refitted_days"], ["2026-11-11", "2026-11-20"])
        after = pd.read_parquet(self.public / "predictions.parquet")
        pd.testing.assert_series_equal(after.provenance, self.history.provenance)
        untouched = ~after.day.isin(record["refitted_days"])
        self.assertTrue(after.loc[untouched, "prediction"].eq(1.0).all())
        self.assertTrue(after.loc[~untouched, "prediction"].gt(1000).all())
        revised = after.day.eq("2026-11-09")
        np.testing.assert_allclose(after.loc[revised, "actual"] - self.history.loc[revised, "actual"], 1000)
        np.testing.assert_allclose(integrity.read_cache(self.root, "load").reindex(self.fresh.index), self.fresh)
        self.assertTrue((self.public / "reconstructed/2026-11-20.parquet").exists())
        self.assertFalse((self.public / "reconstructed/2026-11-11.parquet").exists())
        self.assertTrue((self.public / "revisions/2026-12-06.json").exists())
        # A second comparison finds nothing left to repair.
        self.assertTrue(integrity.compare(integrity.read_cache(self.root, "load"), self.fresh).empty)

    def test_failed_refit_changes_nothing(self):
        table = integrity.compare(self.load, self.fresh)
        with mock.patch("utils.load.model.fit", side_effect=RuntimeError):
            with self.assertRaises(RuntimeError):
                integrity.apply_load(self.root, self.fresh, table, pd.Timestamp("2026-12-06"))
        np.testing.assert_allclose(integrity.read_cache(self.root, "load").reindex(self.load.index), self.load)
        pd.testing.assert_frame_equal(pd.read_parquet(self.public / "predictions.parquet"), self.history)


if __name__ == "__main__":
    unittest.main()
