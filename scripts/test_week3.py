from pathlib import Path
import sys
import unittest
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import workflow as w
from week3 import Experiment


def fixture():
    t=pd.date_range('2025-01-01','2026-12-01',freq='h',tz='UTC')
    return {name:pd.DataFrame({'timestamp':t,name:offset+np.sin(np.arange(len(t))/24)+.001*np.arange(len(t))})
        for name,offset in [('demand',50),('res_demand',-10)]}


class Week3Tests(unittest.TestCase):
    def test_future_data_cannot_change_any_method(self):
        data=fixture();changed={k:v.copy() for k,v in data.items()}
        cutoff=w.schedule('2026-11-18')[0]-pd.Timedelta(hours=24)
        for target,frame in changed.items():
            frame.loc[frame.timestamp+pd.Timedelta(hours=1)>=cutoff,target]=1e8
        old,new=Experiment(data),Experiment(changed)
        for method in ['week2','calibrated_week2','lag_ridge','blend']:
            before=old.predict('2026-11-18','res_demand',method)
            after=new.predict('2026-11-18','res_demand',method)
            np.testing.assert_allclose(before,after)
            self.assertTrue(np.isfinite(before).all())
            self.assertTrue((np.diff(before,axis=1)>=0).all())

    def test_weekly_lags_preserve_local_clock_across_dst(self):
        times=pd.DatetimeIndex(['2026-10-30 10:00Z'])
        previous=pd.Timestamp('2026-10-23 09:00Z')
        series=pd.Series([123.],index=pd.DatetimeIndex([previous]))
        x=Experiment.matrix(series,times)
        self.assertEqual(x[0,-3],123.)

    def test_final_forecast_uses_actual_fetch_cutoff(self):
        data=fixture();experiment=Experiment(data)
        now=pd.Timestamp('2026-11-18 12:00Z')
        history=experiment.history('2026-11-18','demand',now)
        self.assertTrue((history.timestamp+pd.Timedelta(hours=1)<now-pd.Timedelta(hours=24)).all())


if __name__=='__main__':unittest.main()
