import sys
from pathlib import Path
import unittest
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import workflow as w
import week3
from week4 import WeatherExperiment,choose_recent,VARIABLES,SITES


def fixture():
    times=pd.date_range('2025-01-01','2026-12-01',freq='h',tz='UTC')
    data={t:pd.DataFrame({'timestamp':times,t:offset+np.sin(np.arange(len(times))/24)+np.arange(len(times))*.0001})
        for t,offset in [('demand',60),('res_demand',20),('temperature',10),('wind',3)]}
    dates=[d.strftime('%Y-%m-%d') for d in pd.date_range('2026-04-08','2026-11-25',freq='W-WED')]
    exp=object.__new__(WeatherExperiment)
    exp.data=data;exp.dates=dates;exp.runs={};exp.tables={};exp.models={};exp.points={};exp.previous=week3.Experiment(data)
    for date in dates:
        t=pd.date_range(date+' 06:00',periods=96,freq='h',tz='UTC')
        exp.runs[date]=pd.DataFrame({f'{v}_{i}':(t.hour.astype(float) if v=='shortwave_radiation' else np.full(len(t),10.+i)) for i in range(len(SITES)) for v in VARIABLES},index=t)
    return exp


class Week4Tests(unittest.TestCase):
    def test_future_observations_do_not_change_new_forecasts(self):
        old=fixture();new=fixture()
        cutoff=w.schedule('2026-11-25')[0]-pd.Timedelta(hours=24)
        for target,frame in new.data.items():
            frame.loc[frame.timestamp+pd.Timedelta(hours=1)>=cutoff,target]=1e9
        for target in w.TARGETS:
            _,et,wt=w.schedule('2026-11-25');times=et if target in ['demand','res_demand'] else wt
            a=old.predict('2026-11-25',target,times);b=new.predict('2026-11-25',target,times)
            np.testing.assert_allclose(a,b)
            self.assertTrue((np.diff(a,axis=1)>=0).all());self.assertTrue(np.isfinite(a).all())

    def test_energy_radiation_uses_interval_end(self):
        exp=fixture();times=pd.DatetimeIndex(['2026-11-27 10:00Z'])
        x=exp.design('2026-11-25',times,'res_demand')
        self.assertEqual(x[0,17],.011)

    def test_adaptive_choice_excludes_same_and_future_weeks(self):
        dates=[d.strftime('%Y-%m-%d') for d in pd.date_range('2026-10-14','2026-11-18',freq='W-WED')]
        # Explicit nested iteration keeps one matched row per horizon.
        rows=[]
        for d in dates:
            for m,score in [('previous',2.),('weather_ridge',1.)]:
                for h in w.H:rows.append(dict(date=d,target='demand',method=m,horizon=h,score=score))
        data=pd.DataFrame(rows);self.assertEqual(choose_recent(data,'2026-11-25','demand'),('weather_ridge',6))
        future=data.copy();future['date']='2026-11-25';future['score']=1000
        self.assertEqual(choose_recent(pd.concat([data,future]),'2026-11-25','demand'),('weather_ridge',6))
        with self.assertRaises(ValueError):choose_recent(data.iloc[:-1],'2026-11-25','demand')

    def test_selected_final_methods_follow_saved_evidence(self):
        root=Path(__file__).resolve().parents[1]
        scores=pd.concat([pd.read_csv(root/'evaluation/week4/development.csv'),pd.read_csv(root/'evaluation/week4/validation.csv')])
        for target in ['demand','res_demand']:
            self.assertEqual(choose_recent(scores,'2026-11-25',target)[0],'weather_ridge')
        w.validate(pd.read_csv(root/'submissions/20261125_Timecoders_week4_final.csv'))


if __name__=='__main__':unittest.main()
