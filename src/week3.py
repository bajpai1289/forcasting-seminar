"""Week 3: causal weekly-lag ridge model and rolling quantile calibration."""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
import workflow as w
import week2

METHODS=['week2','calibrated_week2','lag_ridge','blend']
ENERGY=['demand','res_demand']

class Experiment:
    def __init__(self,data,lag=24):
        self.data=data
        self.lag=lag
        self.cache={}
        self.point_cache={}

    def history(self,date,target,now=None):
        cutoff=w.schedule(date)[0]
        if now is not None:
            cutoff=min(cutoff,now)
        cutoff-=pd.Timedelta(hours=self.lag)
        frame=self.data[target]
        return frame.loc[frame.timestamp+pd.Timedelta(hours=1)<cutoff].sort_values('timestamp')

    @staticmethod
    def matrix(series,times):
        times=pd.DatetimeIndex(times)
        local=times.tz_convert('Europe/Berlin')
        naive=local.tz_localize(None)
        cols=[np.ones(len(times))]
        cols += [(local.hour==i).astype(float) for i in range(1,24)]
        cols += [(local.dayofweek==i).astype(float) for i in range(1,7)]
        cols += [np.sin(2*np.pi*local.dayofyear/365.25),np.cos(2*np.pi*local.dayofyear/365.25)]
        for days in [7,14,21]:
            # Preserve local clock hours across daylight-saving changes.
            old=(naive-pd.Timedelta(days=days)).tz_localize('Europe/Berlin',ambiguous='NaT',nonexistent='NaT').tz_convert('UTC')
            cols.append(series.reindex(old).to_numpy())
        return np.column_stack(cols)

    def point(self,date,target,now=None):
        key=(date,target,str(now))
        if key in self.point_cache:
            return self.point_cache[key]
        history=self.history(date,target,now)
        series=history.set_index('timestamp')[target]
        recent=history.loc[history.timestamp>=history.timestamp.max()-pd.Timedelta(days=180)]
        x=self.matrix(series,recent.timestamp)
        y=recent[target].to_numpy()
        valid=np.isfinite(x).all(axis=1)&np.isfinite(y)
        x,y=x[valid],y[valid]
        if len(y)<1000:
            raise ValueError(f'Insufficient ridge training data: {target}, {date}')
        mean=x.mean(axis=0); scale=x.std(axis=0); mean[0]=0;scale[scale<1e-8]=1
        x=(x-mean)/scale
        penalty=np.eye(x.shape[1])*30
        penalty[0,0]=0
        beta=np.linalg.solve(x.T@x+penalty,x.T@y)
        times=w.schedule(date)[1]
        xt=self.matrix(series,times)
        if not np.isfinite(xt).all():
            raise ValueError(f'Missing weekly lag for {target}, {date}')
        point=((xt-mean)/scale)@beta
        self.point_cache[key]=point
        return point

    def base(self,date,target,now=None):
        return week2.energy_predict(self.history(date,target,now),w.schedule(date)[1],target,
            'shifted20' if target=='demand' else 'recent12')

    def predict(self,date,target,method,now=None):
        key=(date,target,method,str(now))
        if key in self.cache:
            return self.cache[key]
        base=self.base(date,target,now)
        if method=='week2':
            result=base
        else:
            # Historical calibration outcomes must have completed before cutoff.
            cutoff=w.schedule(date)[0]
            if now is not None: cutoff=min(cutoff,now)
            cutoff-=pd.Timedelta(hours=self.lag)
            errors=[]
            for old_day in pd.date_range(pd.Timestamp(date)-pd.Timedelta(weeks=12),pd.Timestamp(date)-pd.Timedelta(weeks=1),freq='W-WED'):
                old=old_day.strftime('%Y-%m-%d'); times=w.schedule(old)[1]
                if times.max()+pd.Timedelta(hours=1)>=cutoff:
                    continue
                actual=self.data[target].set_index('timestamp')[target].reindex(times).to_numpy()
                if not np.isfinite(actual).all():
                    raise ValueError(f'Missing calibration outcomes: {old}, {target}')
                if method=='calibrated_week2':
                    errors.append(actual[:,None]-self.base(old,target))
                else:
                    errors.append(actual-self.point(old,target))
            if len(errors)<8:
                raise ValueError('Insufficient completed calibration weeks')
            if method=='calibrated_week2':
                pooled=np.concatenate(errors,axis=0)
                adjustment=np.array([np.quantile(pooled[:,j],q) for j,q in enumerate(w.Q)])
                result=base+adjustment[None,:]
            else:
                pooled=np.concatenate(errors)
                ridge=self.point(date,target,now)[:,None]+np.quantile(pooled,w.Q)[None,:]
                result=.5*ridge+.5*base if method=='blend' else ridge
        result=np.sort(result,axis=1)
        if target=='demand':result=np.maximum(result,0)
        self.cache[key]=result
        return result

    def evaluate(self,dates):
        rows=[]
        for day in dates:
            date=day.strftime('%Y-%m-%d');times=w.schedule(date)[1]
            for target in ENERGY:
                actual=self.data[target].set_index('timestamp')[target].reindex(times).to_numpy()
                if not np.isfinite(actual).all(): raise ValueError(f'Missing evaluation outcomes {date}, {target}')
                for method in METHODS:
                    prediction=self.predict(date,target,method)
                    for h,y,q in zip(w.H,actual,prediction):
                        rows.append(dict(date=date,target=target,method=method,horizon=h,score=w.score(y,q).mean(),course_sum_score=w.score(y,q).sum(),
                            coverage50=float(q[1]<=y<=q[3]),coverage95=float(q[0]<=y<=q[4]),
                            actual=y,median=q[2],width95=q[4]-q[0]))
        return pd.DataFrame(rows)


def run(date='2026-11-18',evaluate_only=False,identifier='Timecoders_week3'):
    data=w.load_data(w.ROOT/'data'/'raw')
    exp=Experiment(data)
    out=w.ROOT/'evaluation'/'week3';out.mkdir(parents=True,exist_ok=True)
    # These dates were specified before scoring this experiment. Older evaluation
    # weeks were inspected in week 2, so this is retrospective evidence, not a new untouched test.
    development=exp.evaluate(pd.date_range('2026-07-01','2026-09-30',freq='W-WED'))
    table=development.groupby(['target','method']).score.mean().unstack()
    chosen={}
    for target in ENERGY:
        best=table.loc[target].idxmin()
        chosen[target]=best if table.loc[target,best]<.98*table.loc[target,'week2'] else 'week2'
    print('DEVELOPMENT\n',table.to_string(),flush=True)
    print('FIXED CHOICES',chosen,flush=True)
    validation=exp.evaluate(pd.date_range('2026-10-07','2026-11-11',freq='W-WED'))
    summary=validation.groupby(['target','method'])[['score','course_sum_score','coverage50','coverage95','width95']].mean()
    development.to_csv(out/'development.csv',index=False)
    validation.to_csv(out/'validation.csv',index=False)
    summary.to_csv(out/'summary.csv')
    (out/'selection.json').write_text(json.dumps(dict(chosen=chosen,selected_through='2026-09-30',
        evaluated_through='2026-11-11',energy_availability_lag_hours=24,
        limitations='Revised observation vintages; assumed availability lag. Most validation weeks were inspected in prior work.'),indent=2),encoding='utf-8')
    print('VALIDATION\n',summary.to_string(),flush=True)
    # Score the actual saved prior-week forecast, never substitute a refit model.
    previous=w.ROOT/'submissions'/'20261111_Timecoders_v2.csv'
    if previous.exists():
        old=pd.read_csv(previous);rows=[];_,et,wt=w.schedule('2026-11-11')
        for target in w.TARGETS:
            truth=data[target].set_index('timestamp')[target].reindex(et if target in ENERGY else wt)
            qs=old.loc[old.target==target,w.QC].to_numpy()
            for h,y,q in zip(w.H,truth,qs):
                if not np.isfinite(y):raise ValueError(f'Missing last-week outcome {target}')
                rows.append(dict(target=target,horizon=h,actual=y,median=q[2],score=w.score(y,q).mean(),course_sum_score=w.score(y,q).sum(),
                    coverage50=float(q[1]<=y<=q[3]),coverage95=float(q[0]<=y<=q[4])))
        pd.DataFrame(rows).to_csv(out/'saved_nov11_scores.csv',index=False)
        print('SAVED NOV11\n',pd.DataFrame(rows).groupby('target')[['score','coverage50','coverage95']].mean().to_string(),flush=True)
    if evaluate_only:return chosen
    now=pd.Timestamp.now(tz='UTC');cutoff=w.schedule(date)[0]
    if now>cutoff or now.tz_convert('Europe/Berlin').date()!=pd.Timestamp(date).date():
        raise ValueError('Fetch live forecasts on submission Wednesday before the deadline')
    if not identifier or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in identifier):raise ValueError('Invalid identifier')
    destination=w.ROOT/'submissions'/f'{pd.Timestamp(date):%Y%m%d}_{identifier}.csv'
    if destination.exists():raise FileExistsError(destination)
    frame=w.generate(data,date,'ensemble',available_at=now)
    for target in ENERGY:
        frame.loc[frame.target==target,w.QC]=exp.predict(date,target,chosen[target],now)
    w.validate(frame)
    frame.to_csv(destination,index=False,float_format='%.5f');w.validate(pd.read_csv(destination))
    destination.with_suffix('.metadata.json').write_text(json.dumps(dict(fetched_at=str(now),date=date,chosen=chosen,
        weather='ECMWF IFS 0.25-degree raw ensemble; archived response',energy_availability_lag_hours=24,
        latest_observations={k:str(v.timestamp.max()) for k,v in data.items()}),indent=2),encoding='utf-8')
    print(frame.to_string(index=False),flush=True);print('SAVED',destination,flush=True)
    return chosen


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--forecast-date',default='2026-11-18')
    parser.add_argument('--identifier',default='Timecoders_week3')
    parser.add_argument('--evaluate-only',action='store_true')
    args=parser.parse_args();run(args.forecast_date,args.evaluate_only,args.identifier)
