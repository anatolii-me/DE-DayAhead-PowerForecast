"""ENTSO-E revisions: comparison, download, daily refresh and journal."""

import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from test_load_pipeline import TZ, SyntheticSources, local_days
from utils import integrity
from utils.load import data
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


class RefreshTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root, True)
        self.public = self.root / data.PUBLIC
        self.load = SyntheticSources(pd.Timestamp("2026-10-01"), pd.Timestamp("2026-12-04")).load
        data.save_parquet(self.load.to_frame(), self.public / "source_cache/load_actual.parquet")
        self.fresh = self.load.copy()
        self.fresh.loc[delivery_grid("2026-11-09")] += 1000

    def refresh(self, day="2026-12-06", failed=()):
        with mock.patch.object(integrity, "download", lambda *args, **limits: (self.fresh, list(failed))):
            return integrity.refresh(self.root, "load", None, pd.Timestamp(day))

    def journal(self, day="2026-12-06"):
        return json.loads((self.public / f"revisions/{day}.json").read_text())

    def test_revision_reaches_the_cache_and_the_journal(self):
        self.refresh()
        np.testing.assert_allclose(integrity.read_cache(self.root, "load").reindex(self.fresh.index), self.fresh)
        journal = self.journal()
        self.assertEqual(list(journal["days"]), ["2026-11-09"])
        self.assertEqual(journal["days"]["2026-11-09"]["mean_mw"], 1000.0)
        self.assertIn("accepted_at_utc", journal)

    def test_refresh_runs_once_a_day_unless_a_period_failed(self):
        self.refresh(failed=["2026-10-01 to 2026-10-31"])
        self.fresh.loc[delivery_grid("2026-11-12")] += 500
        self.refresh()  # retried, and the journal of the day is extended
        self.assertEqual(list(self.journal()["days"]), ["2026-11-09", "2026-11-12"])
        self.fresh += 500
        self.assertEqual(self.refresh()["changed_days"], 1)  # skipped
        self.assertGreater(self.refresh("2026-12-07")["changed_days"], 1)

    def test_empty_or_faulty_response_keeps_cached_values(self):
        self.fresh = self.fresh.iloc[:0]
        self.refresh(failed=["everything"])
        self.fresh = self.load * 0.5
        result = self.refresh()
        self.assertTrue(result["rejected_days"])
        np.testing.assert_allclose(integrity.read_cache(self.root, "load").reindex(self.load.index), self.load)
        self.assertFalse((self.public / "revisions/2026-12-06.json").exists())

    def test_offshore_cache_accepts_revisions(self):
        public = self.root / "dashboard_data"
        index = delivery_grid("2026-09-01")
        data.save_parquet(pd.DataFrame({"gen_wind_off_act": 1000.0}, index=index), public / "source_cache/generation.parquet")
        fresh = pd.Series(1200.0, index=index[:50])
        with mock.patch.object(integrity, "download", lambda *args, **limits: (fresh, [])):
            integrity.refresh(self.root, "offshore", None, pd.Timestamp("2026-12-06"))
        self.assertEqual(integrity.read_cache(self.root, "offshore").value_counts().to_dict(), {1200.0: 50, 1000.0: 46})


if __name__ == "__main__":
    unittest.main()
