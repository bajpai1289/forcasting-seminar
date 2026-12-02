import sys
from pathlib import Path
import unittest
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import workflow as w
import week2

class Week2Tests(unittest.TestCase):
    def test_recent_window_and_negative_residual(self):
        times=pd.date_range('2026-01-02 11:00',periods=25,freq='7D',tz='Europe/Berlin').tz_convert('UTC')
        history=pd.DataFrame({'timestamp':times,'res_demand':np.arange(25)-20.})
        result=week2.energy_predict(history,pd.DatetimeIndex([times[-1]+pd.Timedelta(days=7)]),'res_demand','recent12')
        np.testing.assert_allclose(result[0],np.quantile(np.arange(13,25)-20.,w.Q))
        self.assertLess(result[0,0],0)

    def test_shift_is_ordered_and_moves_level(self):
        times=pd.date_range('2026-01-01',periods=5000,freq='h',tz='UTC')
        values=np.full(len(times),50.)
        values[-24*14:]=60.
        history=pd.DataFrame({'timestamp':times,'demand':values})
        target=pd.DatetimeIndex([pd.Timestamp('2026-08-07 10:00Z')])
        baseline=week2.energy_predict(history,target,'demand','baseline20')
        adjusted=week2.energy_predict(history,target,'demand','shifted20')
        self.assertTrue((np.diff(adjusted,axis=1)>=0).all())
        self.assertGreater(adjusted[0,2],baseline[0,2])

if __name__=='__main__':
    unittest.main()

