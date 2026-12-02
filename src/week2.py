"""Week-two energy comparison and ensemble-weather submission."""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
import workflow as w

CANDIDATES = ['baseline20', 'recent8', 'recent12', 'shifted20']


def energy_predict(history, times, target, method):
    zone = history.timestamp.dt.tz_convert('Europe/Berlin')
    result = []
    for time in times.tz_convert('Europe/Berlin'):
        sample = history.loc[(zone.dt.dayofweek == time.dayofweek) & (zone.dt.hour == time.hour), target].tail(20)
        if len(sample) < 20:
            raise ValueError(f'Need 20 matching observations for {target} at {time}')
        n = {'baseline20':20, 'recent8':8, 'recent12':12, 'shifted20':20}[method]
        quantiles = np.quantile(sample.tail(n), w.Q)
        if method == 'shifted20':
            # Estimate a recent level change at this clock hour using completed
            # weekdays or weekend days, as appropriate for the target day.
            matching = history.loc[(zone.dt.hour == time.hour) & ((zone.dt.dayofweek >= 5) == (time.dayofweek >= 5))]
            recent = matching.loc[matching.timestamp >= history.timestamp.max() - pd.Timedelta(days=14), target]
            older = matching.loc[matching.timestamp >= history.timestamp.max() - pd.Timedelta(days=140), target]
            if len(recent) >= 3:
                quantiles += recent.median() - older.median()
        if target == 'demand':
            quantiles = np.maximum(quantiles, 0)
        result.append(quantiles)
    return np.asarray(result)


def evaluate(data, dates, lag=24):
    rows = []
    for day in dates:
        date = day.strftime('%Y-%m-%d')
        cutoff, times, _ = w.schedule(date)
        cutoff -= pd.Timedelta(hours=lag)
        for target in ['demand', 'res_demand']:
            frame = data[target]
            history = frame.loc[frame.timestamp + pd.Timedelta(hours=1) < cutoff]
            actuals = frame.set_index('timestamp')[target].reindex(times)
            if actuals.isna().any():
                raise ValueError(f'Missing outcomes for {date}, {target}; no silent selection bias')
            for method in CANDIDATES:
                prediction = energy_predict(history, times, target, method)
                for h, actual, q in zip(w.H, actuals, prediction):
                    rows.append(dict(date=date, target=target, method=method, horizon=h,
                        score=w.score(actual, q).mean(), coverage50=float(q[1] <= actual <= q[3]),
                        coverage95=float(q[0] <= actual <= q[4])))
    return pd.DataFrame(rows)


def compare(data, out):
    # All candidate choice is made before the October holdout and Nov 4 outcome.
    development = evaluate(data, pd.date_range('2026-07-01', '2026-09-30', freq='W-WED'))
    holdout = evaluate(data, pd.date_range('2026-10-07', '2026-11-04', freq='W-WED'))
    table = development.groupby(['target','method']).score.mean().unstack()
    chosen = {}
    for target in table.index:
        best = table.loc[target].idxmin()
        # Retain the baseline unless development improvement exceeds 2%.
        chosen[target] = best if table.loc[target,best] < .98*table.loc[target,'baseline20'] else 'baseline20'
    out.mkdir(parents=True, exist_ok=True)
    development.to_csv(out/'development_scores.csv', index=False)
    holdout.to_csv(out/'holdout_scores.csv', index=False)
    summary = holdout.groupby(['target','method'])[['score','coverage50','coverage95']].mean()
    summary.to_csv(out/'holdout_summary.csv')
    (out/'selection.json').write_text(json.dumps(dict(chosen=chosen, development_end='2026-09-30',
        holdout_end='2026-11-04', availability_lag_hours=24, warning='Current revised observations; historical publication availability assumed, not reconstructed.'), indent=2), encoding='utf-8')
    print('DEVELOPMENT\n', table.to_string())
    print('FIXED CHOICES', chosen)
    print('HOLDOUT\n', summary.to_string())
    return chosen


def forecast(data, date, chosen, destination, weather='ensemble'):
    cutoff, times, _ = w.schedule(date)
    now = pd.Timestamp.now(tz='UTC')
    if weather == 'ensemble' and (now > cutoff or now.tz_convert('Europe/Berlin').date() != pd.Timestamp(date).date()):
        raise ValueError('Fetch live ensemble on submission Wednesday before the deadline')
    # Base generation validates all rows and archives the live ensemble response.
    frame = w.generate(data, date, method=weather, available_at=now)
    cutoff = min(cutoff, now) - pd.Timedelta(hours=24)
    for target in ['demand','res_demand']:
        history = data[target].loc[data[target].timestamp + pd.Timedelta(hours=1) < cutoff]
        frame.loc[frame.target == target, w.QC] = energy_predict(history, times, target, chosen[target])
    w.validate(frame)
    if destination.exists():
        raise FileExistsError(f'Preserving {destination}')
    destination.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(destination,index=False,float_format='%.5f')
    w.validate(pd.read_csv(destination))
    destination.with_suffix('.metadata.json').write_text(json.dumps(dict(fetched_at=str(now), forecast_date=date,
        chosen=chosen, weather=weather, energy_availability_lag_hours=24,
        energy_target_interval_starts_utc=[str(t) for t in times],
        latest_stored_observations={k:str(v.timestamp.max()) for k,v in data.items()}), indent=2), encoding='utf-8')
    print(frame.to_string(index=False))
    print('Saved',destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--forecast-date',default='2026-11-11')
    parser.add_argument('--raw',type=Path,default=w.ROOT/'data'/'raw')
    parser.add_argument('--evaluate-only',action='store_true')
    parser.add_argument('--weather',choices=['ensemble','regression'],default='ensemble')
    parser.add_argument('--identifier',default='Timecoders_v2')
    args=parser.parse_args()
    if not args.identifier or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in args.identifier):
        parser.error('Invalid identifier')
    data=w.load_data(args.raw)
    chosen=compare(data,w.ROOT/'evaluation'/'week2')
    if not args.evaluate_only:
        destination=w.ROOT/'submissions'/f'{pd.Timestamp(args.forecast_date):%Y%m%d}_{args.identifier}.csv'
        forecast(data,args.forecast_date,chosen,destination,args.weather)


if __name__ == '__main__':
    main()
