"""Correctly timed seminar forecasts and historical evaluation."""
from pathlib import Path
import argparse
import json
import urllib.request
import urllib.parse
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
Q = [.025, .25, .5, .75, .975]
QC = ['q0.025', 'q0.25', 'q0.5', 'q0.75', 'q0.975']
H = [36, 40, 44, 60, 64, 68]
TARGETS = ['demand', 'res_demand', 'temperature', 'wind']
COLS = ['forecast_date', 'target', 'horizon', *QC]


def schedule(date):
    day = pd.Timestamp(date)
    if day.tzinfo is not None or day != day.normalize() or day.dayofweek != 2:
        raise ValueError('Use a Wednesday date in YYYY-MM-DD format')
    labels = pd.DatetimeIndex([day + pd.Timedelta(days=d, hours=h) for d in [2, 3] for h in [12, 16, 20]])
    # Energy timestamps identify interval STARTS; seminar targets identify ENDS.
    energy = labels.tz_localize('Europe/Berlin').tz_convert('UTC') - pd.Timedelta(hours=1)
    weather = labels.tz_localize('UTC')
    cutoff = (day + pd.Timedelta(hours=23, minutes=59)).tz_localize('Europe/Berlin').tz_convert('UTC')
    return cutoff, energy, weather


def load_data(raw):
    energy = pd.read_csv(raw / 'energy_data_2020_2026.csv')
    hour = pd.to_numeric(energy['hour'], errors='coerce')
    if not hour.dropna().between(1, 24).all():
        raise ValueError('Expected energy hour values 1 through 24')
    start = pd.to_datetime(energy['date'], errors='coerce') + pd.to_timedelta(hour-1, unit='h')
    energy['timestamp'] = start.dt.tz_localize('Europe/Berlin', ambiguous='NaT', nonexistent='NaT').dt.tz_convert('UTC')
    energy = energy.rename(columns={'load': 'demand', 'residual_load': 'res_demand'})
    result = {}
    for target in TARGETS:
        if target in ['demand', 'res_demand']:
            frame = energy[['timestamp', target]].copy()
        else:
            product, column = ('tu', 'TT_TU') if target == 'temperature' else ('ff', 'F')
            files = sorted(raw.glob(f'produkt_{product}_*.txt'))
            if not files:
                raise FileNotFoundError(f'Missing produkt_{product}_*.txt in {raw}')
            frames = []
            for file in files:
                f = pd.read_csv(file, sep=';', skipinitialspace=True)
                f.columns = f.columns.str.strip()
                f['timestamp'] = pd.to_datetime(f.MESS_DATUM.astype(str).str.strip(), format='%Y%m%d%H', utc=True, errors='coerce')
                f[target] = pd.to_numeric(f[column], errors='coerce').replace(-999, np.nan)
                frames.append(f[['timestamp', target]])
            frame = pd.concat(frames)
        frame[target] = pd.to_numeric(frame[target], errors='coerce')
        frame = frame.replace([np.inf, -np.inf], np.nan).dropna().sort_values('timestamp')
        result[target] = frame.drop_duplicates('timestamp', keep='last')
    return result


def features(times, reference):
    t = pd.DatetimeIndex(times)
    return np.column_stack([np.ones(len(t)), np.sin(2*np.pi*t.hour/24), np.cos(2*np.pi*t.hour/24),
        np.sin(2*np.pi*t.dayofweek/7), np.cos(2*np.pi*t.dayofweek/7),
        np.sin(2*np.pi*t.dayofyear/365.25), np.cos(2*np.pi*t.dayofyear/365.25),
        (t-reference)/pd.Timedelta(days=1)])


def predict(history, times, target, method):
    if method == 'seasonal' or target in ['demand', 'res_demand']:
        zone = 'Europe/Berlin' if target in ['demand', 'res_demand'] else 'UTC'
        clock = history.timestamp.dt.tz_convert(zone)
        result = []
        for time in times.tz_convert(zone):
            sample = history.loc[(clock.dt.dayofweek == time.dayofweek) & (clock.dt.hour == time.hour), target].tail(8)
            if len(sample) < 5:
                raise ValueError(f'Insufficient matching history for {target}: {len(sample)}')
            result.append(np.quantile(sample, Q, method='linear'))
        return np.asarray(result)
    if len(history) < 100:
        raise ValueError(f'Need 100 observations for {target}')
    reference = history.timestamp.iloc[0]
    x, y = features(history.timestamp, reference), history[target].to_numpy()
    split = int(.8 * len(history))
    beta = np.linalg.lstsq(x[:split], y[:split], rcond=None)[0]
    errors = y[split:] - x[split:] @ beta
    beta = np.linalg.lstsq(x, y, rcond=None)[0]
    result = (features(times, reference) @ beta)[:, None] + np.quantile(errors, Q)[None, :]
    return np.maximum(result, 0) if target == 'wind' else result


def fetch_ensemble(times):
    params = dict(latitude=50.05, longitude=8.60, models='ecmwf_ifs025_ensemble', hourly='temperature_2m,wind_speed_10m',
                  wind_speed_unit='ms', temperature_unit='celsius', timezone='GMT', forecast_days=7, temporal_resolution='hourly')
    url = 'https://ensemble-api.open-meteo.com/v1/ensemble?' + urllib.parse.urlencode(params)
    with urllib.request.urlopen(url, timeout=60) as response:
        payload = json.load(response)
    fetched = pd.Timestamp.now(tz='UTC')
    archive = ROOT / 'data' / 'forecast_archive'
    archive.mkdir(parents=True, exist_ok=True)
    (archive / f'{fetched:%Y%m%dT%H%M%S%fZ}.json').write_text(json.dumps(dict(fetched_at=str(fetched), url=url, response=payload)), encoding='utf-8')
    frame = pd.DataFrame(payload['hourly'])
    frame.index = pd.to_datetime(frame.pop('time'), utc=True)
    result = {}
    for target, prefix in [('temperature', 'temperature_2m'), ('wind', 'wind_speed_10m')]:
        members = [c for c in frame if c.startswith(prefix + '_member')]
        if len(members) == 50 and prefix in frame:
            members.insert(0, prefix)
        if len(members) != 51:
            raise ValueError(f'Expected 51 members for {target}, found {len(members)}')
        values = frame.reindex(times)[members].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f'Missing ensemble forecasts for {target}')
        q = np.quantile(values, Q, axis=1, method='linear').T
        med = q[:, [2]]
        q = med + 1.3 * (q - med)
        result[target] = np.maximum(q, 0) if target == 'wind' else q
    return result


def validate(frame):
    if list(frame.columns) != COLS or len(frame) != 24:
        raise ValueError('Expected eight columns in the required order and 24 rows')
    if frame.forecast_date.nunique() != 1 or frame.forecast_date.isna().any():
        raise ValueError('All rows need the same forecast date')
    schedule(frame.forecast_date.iloc[0])
    if set(frame.target) != set(TARGETS):
        raise ValueError('Incorrect targets')
    for target in TARGETS:
        if frame.loc[frame.target == target, 'horizon'].tolist() != [f'{h} hour' for h in H]:
            raise ValueError(f'Incorrect horizons for {target}')
    values = frame[QC].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (np.diff(values, axis=1) < 0).any():
        raise ValueError('Quantiles must be finite and nondecreasing')
    if (frame.loc[frame.target.isin(['demand', 'wind']), QC] < 0).any().any():
        raise ValueError('Demand and wind cannot be negative')


def generate(data, date, method='regression', available_at=None, lag=0):
    cutoff, et, wt = schedule(date)
    if available_at is not None:
        cutoff = min(cutoff, available_at)
    cutoff -= pd.Timedelta(hours=lag)
    predictions, rows = {}, []
    if method == 'ensemble':
        predictions.update(fetch_ensemble(wt))
    for target in TARGETS:
        if target in predictions:
            continue
        frame = data[target]
        is_energy = target in ['demand', 'res_demand']
        # Only completed energy intervals; conservative weather timestamp cutoff.
        usable = frame.timestamp + pd.Timedelta(hours=int(is_energy)) < cutoff
        history = frame.loc[usable].sort_values('timestamp')
        times = et if is_energy else wt
        predictions[target] = predict(history, times, target, method)
    for target in TARGETS:
        for h, values in zip(H, predictions[target]):
            rows.append(dict(forecast_date=date, target=target, horizon=f'{h} hour', **dict(zip(QC, values))))
    result = pd.DataFrame(rows, columns=COLS)
    validate(result)
    return result


def score(actual, predictions):
    error = np.asarray(actual) - np.asarray(predictions)
    return 2 * np.maximum(np.asarray(Q)*error, (np.asarray(Q)-1)*error)


def backtest(data, start, end, lag, output):
    rows, missing = [], 0
    for day in pd.date_range(start, end, freq='W-WED'):
        date = day.strftime('%Y-%m-%d')
        _, et, wt = schedule(date)
        for method in ['seasonal', 'regression']:
            forecast = generate(data, date, method, lag=lag)
            for target in TARGETS:
                times = et if target in ['demand', 'res_demand'] else wt
                actuals = data[target].set_index('timestamp')[target].reindex(times)
                predictions = forecast.loc[forecast.target == target, QC].to_numpy()
                for h, actual, quantiles in zip(H, actuals, predictions):
                    if not np.isfinite(actual):
                        missing += 1
                        continue
                    rows.append(dict(forecast_date=date, model=method, target=target, horizon=h, actual=actual,
                        linQS=score(actual, quantiles).mean(), coverage50=float(quantiles[1] <= actual <= quantiles[3]),
                        coverage95=float(quantiles[0] <= actual <= quantiles[4]),
                        **{f'below_{q}': float(actual <= v) for q, v in zip(QC, quantiles)}))
    details = pd.DataFrame(rows)
    if details.empty:
        raise ValueError('No observed outcomes in requested period')
    output.mkdir(parents=True, exist_ok=True)
    details.to_csv(output / 'backtest_details.csv', index=False)
    group = details.groupby(['model', 'target', 'horizon'])
    metrics = ['linQS', 'coverage50', 'coverage95', *[f'below_{q}' for q in QC]]
    summary = group[metrics].mean()
    summary['n'] = group.size()
    summary = summary.reset_index()
    summary['rank'] = summary.groupby(['target', 'horizon']).linQS.rank(method='average')
    summary.to_csv(output / 'backtest_summary.csv', index=False)
    print(summary.to_string(index=False))
    print('\nMean rank:', summary.groupby('model')['rank'].mean().to_dict())
    print('Missing outcomes skipped:', missing)
    print('Historical publication times are unavailable: availability delay is an explicit assumption.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    create = sub.add_parser('forecast')
    create.add_argument('--forecast-date', required=True)
    create.add_argument('--identifier', default='Timecoders')
    create.add_argument('--weather', choices=['regression', 'seasonal', 'ensemble'], default='regression')
    create.add_argument('--raw', type=Path, default=ROOT/'data'/'raw')
    create.add_argument('--output', type=Path, default=ROOT/'submissions')
    check = sub.add_parser('check')
    check.add_argument('path', type=Path)
    test = sub.add_parser('backtest')
    test.add_argument('--start', required=True)
    test.add_argument('--end', required=True)
    test.add_argument('--availability-lag-hours', type=float, default=24)
    test.add_argument('--raw', type=Path, default=ROOT/'data'/'raw')
    test.add_argument('--output', type=Path, default=ROOT/'evaluation')
    args = parser.parse_args()
    if args.command == 'check':
        validate(pd.read_csv(args.path))
        print('Submission format valid. Accuracy must be assessed separately.')
        return
    data = load_data(args.raw)
    if args.command == 'backtest':
        if args.availability_lag_hours < 0:
            parser.error('Availability delay cannot be negative')
        backtest(data, args.start, args.end, args.availability_lag_hours, args.output)
        return
    now = pd.Timestamp.now(tz='UTC')
    cutoff, et, wt = schedule(args.forecast_date)
    if args.weather == 'ensemble' and (now > cutoff or now.tz_convert('Europe/Berlin').date() != pd.Timestamp(args.forecast_date).date()):
        parser.error('Live ensemble must be fetched on the submission Wednesday before the deadline. Historical evaluation requires archived forecasts.')
    if not args.identifier or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in args.identifier):
        parser.error('Identifier may contain only letters, digits, underscores and hyphens')
    path = args.output / f'{pd.Timestamp(args.forecast_date):%Y%m%d}_{args.identifier}.csv'
    if path.exists():
        raise FileExistsError(f'Preserving existing file: {path}. Choose another identifier or output directory.')
    result = generate(data, args.forecast_date, args.weather, available_at=now)
    args.output.mkdir(parents=True, exist_ok=True)
    result.to_csv(path, index=False, float_format='%.5f')
    validate(pd.read_csv(path))
    print(result.to_string(index=False))
    print('Energy interval starts (UTC):', list(et))
    print('Weather target instants (UTC):', list(wt))
    for target, frame in data.items():
        print(f'Latest stored {target} observation: {frame.timestamp.max()}')
    print('Saved:', path)


if __name__ == '__main__':
    main()
