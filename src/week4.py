"""Week four: archived Wednesday weather runs and weather-driven energy models."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from urllib.request import urlopen
from urllib.parse import urlencode
import argparse,json,time
import numpy as np
import pandas as pd
import workflow as w
import week2
import week3

SITES=[(50.05,8.60),(53.55,9.99),(54.5,7.0),(52.52,13.40),(51.34,12.37),(48.14,11.58)]
VARIABLES=['temperature_2m','wind_speed_100m','shortwave_radiation','wind_speed_10m']
CACHE=w.ROOT/'data'/'single_runs'
OUT=w.ROOT/'evaluation'/'week4'


def fetch_run(date):
    CACHE.mkdir(parents=True,exist_ok=True)
    path=CACHE/f'{date}_06.json'
    params=dict(latitude=','.join(str(x[0]) for x in SITES),longitude=','.join(str(x[1]) for x in SITES),
        hourly=','.join(VARIABLES),models='ecmwf_ifs',run=date+'T06:00',timezone='GMT',wind_speed_unit='ms',forecast_days=4)
    url='https://single-runs-api.open-meteo.com/v1/forecast?'+urlencode(params)
    if path.exists():return json.loads(path.read_text())
    for attempt in range(3):
        try:
            with urlopen(url,timeout=60) as response:payload=json.load(response)
            if not isinstance(payload,list) or len(payload)!=len(SITES):raise ValueError('Expected one response per location')
            saved=dict(run=date+'T06:00Z',fetched_at=str(pd.Timestamp.now(tz='UTC')),url=url,response=payload)
            path.write_text(json.dumps(saved),encoding='utf-8');return saved
        except Exception:
            if attempt==2:raise
            time.sleep(2+attempt)


def frame_run(date):
    saved=fetch_run(date);frames=[]
    for i,payload in enumerate(saved['response']):
        frame=pd.DataFrame(payload['hourly']);frame.index=pd.to_datetime(frame.pop('time'),utc=True)
        if payload['hourly_units']['wind_speed_10m']!='m/s':raise ValueError('Wrong wind units')
        frames.append(frame.rename(columns={c:f'{c}_{i}' for c in frame}))
    return pd.concat(frames,axis=1).sort_index()


def local_lag(times,days):
    naive=pd.DatetimeIndex(times).tz_convert('Europe/Berlin').tz_localize(None)-pd.Timedelta(days=days)
    return naive.tz_localize('Europe/Berlin',ambiguous='NaT',nonexistent='NaT').tz_convert('UTC')


def ridge_fit(x,y):
    mean=x.mean(axis=0);scale=x.std(axis=0);mean[0]=0;scale[scale<1e-8]=1
    a=(x-mean)/scale;penalty=np.eye(a.shape[1])*20;penalty[0,0]=0
    beta=np.linalg.solve(a.T@a+penalty,a.T@y)
    return mean,scale,beta


def ridge_apply(fit,x):
    mean,scale,beta=fit;return ((x-mean)/scale)@beta


class WeatherExperiment:
    def __init__(self,data,dates):
        self.data=data;self.dates=sorted(dates);self.runs={d:frame_run(d) for d in self.dates}
        self.tables={};self.models={};self.points={};self.previous=week3.Experiment(data)

    def design(self,date,times,target):
        times=pd.DatetimeIndex(times);local=times.tz_convert('Europe/Berlin')
        # Radiation is averaged over the preceding hour: use interval END for energy.
        weather_times=times+pd.Timedelta(hours=1) if target in ['demand','res_demand'] else times
        weather=self.runs[date].reindex(weather_times)
        if weather.isna().any().any():raise ValueError(f'Missing run values {date}')
        if target in ['temperature','wind']:
            prefix='temperature_2m_0' if target=='temperature' else 'wind_speed_10m_0'
            v=weather[prefix].to_numpy();h=times.hour
            cols=[np.ones(len(times)),v,np.sin(2*np.pi*h/24),np.cos(2*np.pi*h/24),
                ((times-pd.Timestamp(date,tz='UTC'))/pd.Timedelta(days=1)).to_numpy()]
            if target=='wind':cols.append(v*v)
            return np.column_stack(cols)
        cutoff=w.schedule(date)[0]-pd.Timedelta(hours=24)
        history={t:f.loc[f.timestamp+pd.Timedelta(hours=1)<cutoff].set_index('timestamp')[t] for t,f in self.data.items() if t in ['demand','res_demand']}
        cols=[np.ones(len(times)),np.sin(2*np.pi*local.hour/24),np.cos(2*np.pi*local.hour/24),
              np.sin(4*np.pi*local.hour/24),np.cos(4*np.pi*local.hour/24),(local.dayofweek==5).astype(float),
              np.sin(2*np.pi*local.dayofyear/365.25),np.cos(2*np.pi*local.dayofyear/365.25)]
        for t in ['demand','res_demand']:
            for lag in [7,14]:cols.append(history[t].reindex(local_lag(times,lag)).to_numpy())
        temps=np.column_stack([weather[f'temperature_2m_{i}'] for i in range(len(SITES))])
        average=temps.mean(axis=1)
        cols += [average,np.maximum(15-average,0),np.maximum(average-22,0)]
        # Spatial proxies, not measured national generation or installed-capacity weights.
        if target=='res_demand':
            for i in range(len(SITES)):
                wind=weather[f'wind_speed_100m_{i}'].to_numpy()
                cols += [wind,np.minimum(wind,13)**3/1000,weather[f'shortwave_radiation_{i}'].to_numpy()/1000]
        return np.column_stack(cols)

    def table(self,date,target):
        key=(date,target)
        if key in self.tables:return self.tables[key]
        times=self.runs[date].index
        clock=times.tz_convert('Europe/Berlin') if target in ['demand','res_demand'] else times
        day=pd.Timestamp(date)
        # All Friday and Saturday hours, at the same 2–3 day forecast leads.
        mask=(clock.tz_localize(None).normalize()>=day+pd.Timedelta(days=2))&(clock.tz_localize(None).normalize()<day+pd.Timedelta(days=4))
        times=times[mask]
        y=self.data[target].set_index('timestamp')[target].reindex(times).to_numpy()
        x=self.design(date,times,target)
        good=np.isfinite(y)&np.isfinite(x).all(axis=1)
        self.tables[key]=(x[good],y[good],times[good]);return self.tables[key]

    def fit(self,date,target):
        key=(date,target)
        if key in self.models:return self.models[key]
        cutoff=w.schedule(date)[0]-pd.Timedelta(hours=24)
        # Fixed 26-week training window; every outcome must precede information cutoff.
        old=[d for d in self.dates if pd.Timestamp(date)-pd.Timedelta(weeks=26)<=pd.Timestamp(d)<pd.Timestamp(date)]
        parts=[]
        for d in old:
            x,y,times=self.table(d,target)
            keep=times+pd.Timedelta(hours=1)<cutoff
            if keep.any():parts.append((x[keep],y[keep]))
        if len(parts)<8:raise ValueError(f'Need 8 historical forecast weeks: {date},{target}')
        x=np.concatenate([p[0] for p in parts]);y=np.concatenate([p[1] for p in parts])
        if len(y)<250:raise ValueError('Not enough complete forecast/outcome pairs')
        self.models[key]=ridge_fit(x,y);return self.models[key]

    def predict(self,date,target,times):
        cutoff=w.schedule(date)[0]-pd.Timedelta(hours=24)
        errors=[]
        # Errors are genuine out-of-sample predictions made by older issue-date models.
        for d in self.dates:
            delta=(pd.Timestamp(date)-pd.Timestamp(d)).days
            if not 7<=delta<=42:continue
            x,y,t=self.table(d,target);keep=t+pd.Timedelta(hours=1)<cutoff
            if not keep.any():continue
            errors.extend(y[keep]-ridge_apply(self.fit(d,target),x[keep]))
        if len(errors)<150:raise ValueError('Need at least 150 calibration errors')
        point=ridge_apply(self.fit(date,target),self.design(date,times,target))
        result=point[:,None]+np.quantile(errors,w.Q)[None,:]
        return np.maximum(result,0) if target in ['demand','wind'] else result


def benchmark(history,times,target):
    if target in ['demand','res_demand']:
        return week2.energy_predict(history,times,target,'baseline20')
    return w.predict(history,times,target,'regression')


def evaluate(exp,dates):
    rows=[]
    for date in dates:
        cutoff,et,wt=w.schedule(date);cutoff-=pd.Timedelta(hours=24)
        for target in w.TARGETS:
            times=et if target in ['demand','res_demand'] else wt
            frame=exp.data[target];actual=frame.set_index('timestamp')[target].reindex(times).to_numpy()
            history=frame.loc[frame.timestamp+pd.Timedelta(hours=int(target in ['demand','res_demand']))<cutoff]
            if not np.isfinite(actual).all():raise ValueError(f'Missing test outcomes {date},{target}')
            methods={'weather_ridge':exp.predict(date,target,times),'reference':benchmark(history,times,target)}
            if target in ['demand','res_demand']:
                methods['previous']=exp.previous.predict(date,target,'week2' if target=='demand' else 'calibrated_week2')
            for method,qs in methods.items():
                for h,y,q in zip(w.H,actual,qs):
                    rows.append(dict(date=date,target=target,method=method,horizon=h,actual=y,median=q[2],score=w.score(y,q).sum(),
                        coverage50=float(q[1]<=y<=q[3]),coverage95=float(q[0]<=y<=q[4])))
        print('Evaluated',date,flush=True)
    return pd.DataFrame(rows)


def choose_recent(scores,date,target):
    lower=(pd.Timestamp(date)-pd.Timedelta(weeks=6)).strftime('%Y-%m-%d')
    earlier=scores.loc[(scores.target==target)&(scores.date<date)&(scores.date>=lower)]
    n=earlier.date.nunique()
    if n!=6:raise ValueError('Need six prior completed evaluation weeks for adaptive selection')
    # Both models must cover exactly the same six dates and horizons.
    a=earlier.loc[earlier.method=='previous',['date','horizon']].sort_values(['date','horizon']).reset_index(drop=True)
    b=earlier.loc[earlier.method=='weather_ridge',['date','horizon']].sort_values(['date','horizon']).reset_index(drop=True)
    if not a.equals(b) or len(a)!=36:raise ValueError('Selection requires 36 matched outcomes per method')
    means=earlier.groupby('method').score.mean()
    return ('weather_ridge' if means.weather_ridge<.98*means.previous else 'previous'),n


def run(evaluate_only=False,identifier='Timecoders_week4_final'):
    date='2026-11-25';OUT.mkdir(parents=True,exist_ok=True)
    dates=[x.strftime('%Y-%m-%d') for x in pd.date_range('2026-04-08',date,freq='W-WED')]
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(fetch_run,dates))
    print('Downloaded',len(dates),'Wednesday 06 UTC runs',flush=True)
    data=w.load_data(w.ROOT/'data'/'raw');exp=WeatherExperiment(data,dates)
    # Initial eight-week fitting + six-week calibration history required.
    development=[d for d in dates if '2026-07-15'<=d<='2026-09-30']
    validation=[d for d in dates if '2026-10-07'<=d<='2026-11-18']
    dev=evaluate(exp,development);dev.to_csv(OUT/'development.csv',index=False)
    selected={}
    for target in w.TARGETS:
        table=dev.loc[dev.target==target].groupby('method').score.mean()
        comparator='previous' if target in ['demand','res_demand'] else 'reference'
        selected[target]='weather_ridge' if table.weather_ridge<.98*table[comparator] else comparator
    print('Development',dev.groupby(['target','method']).score.mean().to_string(),flush=True)
    print('Selected',selected,flush=True)
    valid=evaluate(exp,validation);valid.to_csv(OUT/'validation.csv',index=False)
    summary=valid.groupby(['target','method'])[['score','coverage50','coverage95']].mean();summary.to_csv(OUT/'summary.csv')
    print('VALIDATION\n',summary.to_string(),flush=True)
    all_scores=pd.concat([dev,valid],ignore_index=True)
    adaptive=[]
    for d in [*validation,date]:
        for target in ['demand','res_demand']:
            choice,n=choose_recent(all_scores,d,target)
            adaptive.append(dict(date=d,target=target,method=choice,selection_weeks=n))
            if d==date:selected[target]=choice
    decisions=pd.DataFrame(adaptive);decisions.to_csv(OUT/'adaptive_decisions.csv',index=False)
    selected_rows=valid.merge(decisions,on=['date','target','method'],how='inner')
    selected_rows.to_csv(OUT/'adaptive_validation.csv',index=False)
    print('ADAPTIVE ENERGY\n',selected_rows.groupby('target')[['score','coverage50','coverage95']].mean().to_string(),flush=True)
    # Matched comparison to exactly archived live ensemble forecasts, not invented historical runs.
    paired=[]
    for old,path in [('2026-11-11','20261111_Timecoders_v2.csv'),('2026-11-18','20261118_Timecoders_week3.csv')]:
        saved=pd.read_csv(w.ROOT/'submissions'/path)
        for target in ['temperature','wind']:
            subset=valid.loc[(valid.date==old)&(valid.target==target)&(valid.method=='weather_ridge')]
            actual=subset.set_index('horizon').actual.reindex(w.H).to_numpy()
            qs=saved.loc[saved.target==target,w.QC].to_numpy()
            for h,y,q in zip(w.H,actual,qs):paired.append(dict(date=old,target=target,method='saved_ensemble',horizon=h,score=w.score(y,q).sum()))
            paired.extend(subset[['date','target','method','horizon','score']].to_dict('records'))
    paired=pd.DataFrame(paired);paired.to_csv(OUT/'paired_weather.csv',index=False)
    print('PAIRED WEATHER\n',paired.groupby(['target','method']).score.mean().to_string(),flush=True)
    # Raw ensemble remains the default unless the correction improves both archived weeks.
    for target in ['temperature','wind']:
        p=paired.loc[paired.target==target].groupby(['date','method']).score.mean().unstack()
        if selected[target]!='weather_ridge' or not (p.weather_ridge<.98*p.saved_ensemble).all():selected[target]='ensemble'
        else:selected[target]='weather_ridge'
    (OUT/'selection.json').write_text(json.dumps(dict(selected=selected,development_end='2026-09-30',validation_end='2026-11-18',
        note='Energy uses a fixed rolling six-completed-week selection rule, requiring 2% improvement over the actual week3 method. Weather additionally checks two saved issue-time ensembles. Retrospective evidence, not an untouched test.'),indent=2))
    if evaluate_only:return
    now=pd.Timestamp.now(tz='UTC');cutoff,et,wt=w.schedule(date)
    if now>cutoff or now.tz_convert('Europe/Berlin').date()!=pd.Timestamp(date).date():raise ValueError('Must generate on November 25 before deadline')
    # Fixed 06 UTC archive must have had time to be distributed.
    if now<pd.Timestamp(date+'T12:00Z'):raise ValueError('Wait until 12 UTC for the 06 UTC run')
    destination=w.ROOT/'submissions'/f'20261125_{identifier}.csv'
    if destination.exists():raise FileExistsError(destination)
    if not identifier or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in identifier):raise ValueError('Invalid identifier')
    live=w.fetch_ensemble(wt);rows=[]
    for target in w.TARGETS:
        method=selected[target];times=et if target in ['demand','res_demand'] else wt
        if method=='weather_ridge':qs=exp.predict(date,target,times)
        elif method=='ensemble':qs=live[target]
        else:
            frame=data[target];history=frame.loc[frame.timestamp+pd.Timedelta(hours=1)<min(cutoff,now)-pd.Timedelta(hours=24)]
            qs=exp.previous.predict(date,target,'week2' if target=='demand' else 'calibrated_week2',now)
        for h,q in zip(w.H,qs):rows.append(dict(forecast_date=date,target=target,horizon=f'{h} hour',**dict(zip(w.QC,q))))
    frame=pd.DataFrame(rows,columns=w.COLS);w.validate(frame);frame.to_csv(destination,index=False,float_format='%.5f');w.validate(pd.read_csv(destination))
    destination.with_suffix('.metadata.json').write_text(json.dumps(dict(fetched_at=str(now),selected=selected,run=date+'T06:00Z',
        latest_observations={k:str(v.timestamp.max()) for k,v in data.items()},limitations='Revised observations and assumed 24-hour energy availability. Six-location weather proxy, not measured national generation.'),indent=2))
    print('FINAL METHODS',selected,flush=True);print(frame.to_string(index=False),flush=True);print('SAVED',destination,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--evaluate-only',action='store_true');parser.add_argument('--identifier',default='Timecoders_week4_final');args=parser.parse_args();run(args.evaluate_only,args.identifier)
