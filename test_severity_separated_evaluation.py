"""Behavior checks for time leakage and prespecified selection safeguards."""
import unittest
import numpy as np
import pandas as pd
from severity_separated_evaluation import partition, freeze_selection, CANDIDATES, BASELINES


class SeparatedEvaluationTests(unittest.TestCase):
    def test_purge_and_label_ready_boundaries(self):
        meta=pd.DataFrame(dict(start_time=pd.to_datetime(['2021-02-01','2021-03-01','2021-04-01','2021-08-01','2021-08-02','2021-09-30','2021-11-01','2021-12-01']),
            event_group=[1,2,3,4,2,5,5,6]))
        ends=pd.Series(pd.to_datetime(['2021-02-02','2021-03-02','2021-07-01','2021-08-03','2021-08-03','2021-10-01','2023-01-01','2021-12-02']))
        masks=partition(meta,ends,dict(train_before='2021-01-01',selection_start='2021-07-01',evaluation_start='2021-10-01',stop='2022-01-01'))
        self.assertEqual(np.flatnonzero(masks['calibration']).tolist(),[0])
        self.assertEqual(np.flatnonzero(masks['selection']).tolist(),[3,4])
        # Long evaluation intervals stay included; no future-duration admission rule.
        self.assertEqual(np.flatnonzero(masks['evaluation']).tolist(),[6,7])

    def fixture(self):
        y=np.tile(np.arange(1,5),100)
        good=np.full((len(y),4),.1);good[np.arange(len(y)),y-1]=.7
        p={n:good.copy() for n in CANDIDATES}
        baselines={n:np.full_like(good,.25) for n in BASELINES}
        return y,p,baselines,np.array(['s1']*200+['s2']*200)

    def test_ties_prefer_fewer_features_then_raw(self):
        result=freeze_selection(*self.fixture())
        self.assertEqual(result['increment_candidate'],'B_raw')

    def test_no_forced_winner_when_strong_prior_wins(self):
        y,p,b,s=self.fixture()
        p={n:np.full_like(v,.25) for n,v in p.items()}
        good=np.full((len(y),4),.1);good[np.arange(len(y)),y-1]=.7
        b['calibration_prior']=good
        result=freeze_selection(y,p,b,s)
        self.assertIsNone(result['increment_candidate'])
        self.assertEqual(result['research_reference'],'B_raw')

    def test_subgroup_regression_rejects_correction_despite_overall_gain(self):
        y,p,b,s=self.fixture()
        raw=np.full((len(y),4),.2);raw[np.arange(len(y)),y-1]=.4
        correction=raw.copy()
        correction[:200]=.05;correction[np.arange(200),y[:200]-1]=.85
        correction[200:]=.21;correction[np.arange(200,400),y[200:]-1]=.37
        p['B_raw']=raw;p['B_temperature']=correction
        result=freeze_selection(y,p,b,s)
        self.assertLess(result['selection_losses']['B_temperature']['log_loss'],result['selection_losses']['B_raw']['log_loss'])
        self.assertFalse(result['gate_results']['B_temperature']['correction_pass'])

    def test_argmax_change_rejects_correction(self):
        y,p,b,s=self.fixture()
        p['B_temperature']=np.roll(p['B_temperature'],1,axis=1)
        result=freeze_selection(y,p,b,s)
        self.assertFalse(result['gate_results']['B_temperature']['preserves_own_raw_argmax'])
        self.assertNotIn('B_temperature',result['ranking'])


if __name__=='__main__':unittest.main()
