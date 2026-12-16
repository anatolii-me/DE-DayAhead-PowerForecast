"""Offline checks of the load notebook's weather timing and conservation."""
import ast
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / 'notebooks/research_load_model/1_data_preparation.ipynb'
CELLS = json.loads(NOTEBOOK.read_text(encoding='utf-8'))['cells']
SOURCE = ''.join(next(c['source'] for c in CELLS
                      if c['cell_type'] == 'code'
                      and 'def interpolate_point_to_15min' in ''.join(c['source'])))
INSTANT = ['temp', 'wind', 'radinst', 'cloud', 'humrel']


def hourly_group(day='2025-03-30', point=1):
    start = pd.Timestamp(day, tz='Europe/Berlin')
    end = start + pd.DateOffset(days=1)
    times = pd.date_range(start.tz_convert('UTC') - pd.Timedelta(hours=1),
                          end.tz_convert('UTC'), freq='h')
    x = np.arange(len(times), dtype=float)
    return pd.DataFrame({
        'dt_utc': times, 'dt_berlin': times.tz_convert('Europe/Berlin'),
        'dt_run_utc': (start.tz_localize(None) - pd.Timedelta(days=1)).tz_localize('UTC'),
        'point_id': point, 'temp': x / 3, 'wind': x / 10,
        'radinst': np.maximum(0, np.sin(x / 3)) * 800,
        'cloud': x % 3 * 50, 'humrel': x % 3 * 50,
        'rad': x * 7, 'prec': np.where(x % 3 == 0, x / 10, 0),
    })


class LoadWeatherFeatureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Execute the actual notebook helper, without running downloads or exports.
        tree = ast.parse(SOURCE)
        function = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                        and n.name == 'interpolate_point_to_15min')
        namespace = dict(pd=pd, np=np, PchipInterpolator=PchipInterpolator,
                         instant_weather_cols=INSTANT,
                         required_weather_cols=INSTANT + ['rad', 'prec'])
        exec(compile(ast.Module(body=[function], type_ignores=[]), str(NOTEBOOK), 'exec'), namespace)
        cls.interpolate = staticmethod(namespace['interpolate_point_to_15min'])

    def test_instantaneous_knots_bounds_and_independence_from_hourly_mean(self):
        raw = hourly_group()
        result = self.interpolate(raw)
        np.testing.assert_allclose(result[INSTANT].iloc[::4], raw[INSTANT])
        self.assertTrue(result.humrel.between(0, 100).all())
        self.assertTrue(result.radinst.ge(0).all())
        changed = raw.assign(rad=raw.rad * 100, prec=raw.prec * 10)
        pd.testing.assert_frame_equal(result[INSTANT], self.interpolate(changed)[INSTANT])

    def test_hourly_water_and_energy_conservation_and_dry_hours(self):
        raw = hourly_group()
        result = self.interpolate(raw)
        # Each source endpoint supplies the FOUR intervals BEFORE that endpoint.
        for i in range(1, len(raw)):
            quarters = result.iloc[(i - 1) * 4:i * 4]
            self.assertAlmostEqual(quarters.prec.sum(), raw.prec.iloc[i])
            self.assertAlmostEqual(quarters.rad_quarter_hour.sum(), raw.rad.iloc[i])
            np.testing.assert_allclose(quarters.prec, raw.prec.iloc[i] / 4)
        self.assertTrue(result[['prec', 'rad_quarter_hour']].iloc[-1].isna().all())

    def test_invalid_inputs_are_rejected(self):
        raw = hourly_group()
        bad_values = [('humrel', 101), ('humrel', -1), ('prec', -1),
                      ('rad', -1), ('radinst', -1), ('temp', np.inf), ('wind', np.nan)]
        for column, value in bad_values:
            with self.subTest(column=column, value=value):
                bad = raw.copy()
                bad.loc[2, column] = value
                with self.assertRaises(ValueError):
                    self.interpolate(bad)
        with self.assertRaises(ValueError):
            self.interpolate(raw.drop(index=2))
        with self.assertRaises(ValueError):
            self.interpolate(pd.concat([raw.iloc[:2], raw.iloc[1:]]))

    def test_delivery_day_dst_cumulative_alignment_and_zonal_features(self):
        # Run the entire feature cell with all 20 points on 23/24/25-hour days.
        for day, hours in [('2025-03-30', 23), ('2025-03-31', 24), ('2025-10-26', 25)]:
            with self.subTest(day=day):
                raw = pd.concat([hourly_group(day, p) for p in range(1, 21)], ignore_index=True)
                input_weather = raw.rename(columns={
                    'dt_utc': 'datetime_utc', 'dt_berlin': 'datetime_berlin',
                    'dt_run_utc': 'datetime_run_utc', 'temp': 'temperature_2m',
                    'wind': 'wind_speed_10m', 'rad': 'shortwave_radiation',
                    'radinst': 'shortwave_radiation_instant', 'cloud': 'cloud_cover',
                    'humrel': 'relative_humidity_2m', 'prec': 'precipitation',
                }).assign(is_fallback_run=False, region='test', latitude=50, longitude=10)
                input_weather = input_weather.astype({
                    column: 'float32' for column in ['temperature_2m', 'wind_speed_10m',
                                                     'cloud_cover', 'relative_humidity_2m',
                                                     'shortwave_radiation_instant']
                })
                namespace = dict(pd=pd, np=np, CLEAN_DATA_DIR=ROOT)
                with patch.object(pd, 'read_parquet', side_effect=[pd.DataFrame(), input_weather]):
                    exec(compile(SOURCE, str(NOTEBOOK), 'exec'), namespace)
                result = namespace['weather_final']
                self.assertEqual(len(result), hours * 4)
                self.assertEqual(result.temp_1.dtype, np.dtype('float32'))
                self.assertEqual(result.wind_delta_m1_1.dtype, np.dtype('float32'))
                self.assertEqual(result.rad_cum_1.dtype, np.dtype('float64'))
                self.assertTrue(result.dt_utc.is_unique)
                self.assertEqual(result.dt_berlin.iloc[0].hour, 0)
                self.assertEqual(result.dt_berlin.iloc[-1].strftime('%H:%M'), '23:45')
                source = raw.loc[raw.point_id.eq(1)].set_index('dt_utc')
                start = result.dt_utc.iloc[0]
                endpoints = pd.date_range(start + pd.Timedelta(hours=1), periods=hours, freq='h')
                hourly = source.loc[endpoints]
                self.assertAlmostEqual(result.prec_1.sum(), hourly.prec.sum())
                self.assertEqual(result.rad_cum_1.iloc[0], 0)
                expected_energy = np.repeat(hourly.rad.to_numpy() / 4, 4)
                np.testing.assert_allclose(result.rad_cum_1, np.r_[0, np.cumsum(expected_energy)[:-1]])
                self.assertAlmostEqual(result.rad_cum_1.iloc[-1] + expected_energy[-1], hourly.rad.sum())
                self.assertNotIn('rad_1', result)
                for feature in ['radinst', 'humrel', 'prec', 'rad_cum']:
                    np.testing.assert_allclose(result[f'{feature}_1'], result[f'{feature}_north_mean'])
                self.assertFalse(result.filter(regex='delta_[mp]1').isna().any().any())
                self.assertEqual(result.is_interpolated.sum(), hours * 3)


if __name__ == '__main__':
    unittest.main()
