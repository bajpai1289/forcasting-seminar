import importlib.util
from pathlib import Path
import io
import unittest
import contextlib
import uuid

@contextlib.contextmanager
def test_directory():
    path = Path(__file__).resolve().parents[1] / 'tmp' / str(uuid.uuid4())
    path.mkdir(parents=True)
    yield str(path)

import numpy as np
import pandas as pd

spec = importlib.util.spec_from_file_location('workflow', Path(__file__).resolve().parents[1] / 'src' / 'workflow.py')
w = importlib.util.module_from_spec(spec)
spec.loader.exec_module(w)


def fixture():
    times = pd.date_range('2025-01-01', '2026-12-01', freq='h', tz='UTC')
    output = {}
    for target, offset in zip(w.TARGETS, [60, 20, 12, 4]):
        values = offset + np.sin(np.arange(len(times))/24)
        output[target] = pd.DataFrame({'timestamp': times, target: values})
    return output


class WorkflowTests(unittest.TestCase):
    def test_semester_schedules(self):
        cutoff, energy, weather = w.schedule('2026-11-04')
        self.assertEqual(energy[0], pd.Timestamp('2026-11-06 10:00Z'))
        self.assertEqual(weather[0], pd.Timestamp('2026-11-06 12:00Z'))
        self.assertEqual(cutoff, pd.Timestamp('2026-11-04 22:59Z'))
        _, energy, _ = w.schedule('2026-10-21')
        self.assertEqual(energy[0], pd.Timestamp('2026-10-23 09:00Z'))
        with self.assertRaises(ValueError):
            w.schedule('2026-11-05')

    def test_future_observations_cannot_change_forecasts(self):
        data = fixture()
        expected = w.generate(data, '2026-11-04')
        cutoff, _, _ = w.schedule('2026-11-04')
        changed = {k: v.copy() for k, v in data.items()}
        for target, frame in changed.items():
            frame.loc[frame.timestamp >= cutoff, target] = 1000000
        pd.testing.assert_frame_equal(expected, w.generate(changed, '2026-11-04'))
        w.validate(expected)
        self.assertEqual(expected.shape, (24, 8))

    def test_score_scale(self):
        # At the median the course score is absolute error.
        self.assertEqual(w.score(10, np.array([8]*5))[2], 2)
        np.testing.assert_allclose(w.score(10, np.array([10]*5)), 0)

    def test_reject_corrupt_submission(self):
        frame = w.generate(fixture(), '2026-11-04')
        frame.loc[0, 'q0.025'] = 999
        with self.assertRaises(ValueError):
            w.validate(frame)
        frame.loc[0, 'q0.025'] = np.nan
        with self.assertRaises(ValueError):
            w.validate(frame)

    def test_energy_hour_mapping(self):
        with test_directory() as folder:
            raw = Path(folder)
            pd.DataFrame({'date':['2026-11-06'], 'hour':[12], 'load':[55], 'residual_load':[-2]}).to_csv(raw/'energy_data_2020_2026.csv', index=False)
            for product, col in [('tu','TT_TU'), ('ff','F')]:
                pd.DataFrame({'MESS_DATUM':['2026110612'], col:[3]}).to_csv(raw/f'produkt_{product}_test.txt', sep=';', index=False)
            data = w.load_data(raw)
            self.assertEqual(data['demand'].timestamp.iloc[0], pd.Timestamp('2026-11-06 10:00Z'))
            self.assertEqual(data['res_demand'].res_demand.iloc[0], -2)
            self.assertEqual(data['temperature'].timestamp.iloc[0], pd.Timestamp('2026-11-06 12:00Z'))

    def test_ensemble_control_member_and_archive(self):
        from unittest.mock import patch
        from io import BytesIO
        import json
        _, _, times = w.schedule('2026-11-04')
        hourly = {'time': [str(t.tz_localize(None)) for t in times]}
        for prefix in ['temperature_2m', 'wind_speed_10m']:
            hourly[prefix] = [0]*6
            for i in range(1, 51):
                hourly[f'{prefix}_member{i:02}'] = [i]*6
        with test_directory() as folder:
            with patch.object(w, 'ROOT', Path(folder)), patch.object(w.urllib.request, 'urlopen', return_value=BytesIO(json.dumps({'hourly':hourly}).encode())):
                result = w.fetch_ensemble(times)
            np.testing.assert_allclose(result['temperature'][0], np.quantile(np.arange(51), w.Q))
            self.assertEqual(result['wind'].shape, (6, 5))
            self.assertEqual(len(list((Path(folder)/'data'/'forecast_archive').glob('*.json'))), 1)

    def test_backtest_outputs(self):
        with test_directory() as folder:
            with contextlib.redirect_stdout(io.StringIO()):
                w.backtest(fixture(), '2026-10-07', '2026-10-14', 24, Path(folder))
            details = pd.read_csv(Path(folder)/'backtest_details.csv')
            self.assertEqual(len(details), 2*2*24)
            self.assertTrue(np.isfinite(details.linQS).all())
            summary = pd.read_csv(Path(folder)/'backtest_summary.csv')
            self.assertTrue(summary['n'].eq(2).all())


if __name__ == '__main__':
    unittest.main()



