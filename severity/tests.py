"""Consolidated severity regression tests."""
import io
import unittest
import numpy as np
import pandas as pd
from severity_followup import queue_metric
from severity_operational import validate_first_report
from severity_queue_choice_audit import choices
from severity_queue_replay import simulate
from severity_separated_evaluation import partition, freeze_selection, CANDIDATES, BASELINES


class DeadlineTests(unittest.TestCase):
    def test_exact_deadline_and_csv_round_trip(self):
        arrival = np.array([10.123456789, 90.333333333, 130.1])
        frame = pd.DataFrame(dict(grade=[4,4,4], arrival=arrival, stop=480.,
            completion=arrival+np.array([30.,30.000001,29.999999])))
        original = queue_metric(frame)
        restored = queue_metric(pd.read_csv(io.StringIO(frame.to_csv(index=False))))
        self.assertEqual(original['grade4_within30'], 2)
        self.assertEqual(restored, original)


class FirstReportTests(unittest.TestCase):
    def setUp(self):
        self.record = dict(provider='test',schema_version='1',incident_id='synthetic-test',snapshot_id='1',
            first_received_at='2026-01-01T10:00:00Z',snapshot_received_at='2026-01-01T10:01:00Z',
            prediction_at='2026-01-01T10:02:00Z',target_published_at='2026-01-01T11:00:00Z',
            target_grade=4,label_definition_version='test-only',blocked_lanes='unknown',total_lanes='unknown',
            road_closed='unknown',vehicle_movable='unknown')

    def test_unknown_states_are_preserved(self):
        self.assertEqual(validate_first_report(self.record),[])
        self.assertEqual(self.record['blocked_lanes'],'unknown')

    def test_future_snapshot_is_rejected(self):
        self.record['snapshot_received_at']='2026-01-01T10:03:00Z'
        self.assertIn('input snapshot received after prediction',validate_first_report(self.record))

    def test_offset_is_required(self):
        self.record['prediction_at']='2026-01-01T10:02:00'
        self.assertTrue(any('UTC offset' in issue for issue in validate_first_report(self.record)))

    def test_lane_count_consistency(self):
        self.record.update(blocked_lanes=3,total_lanes=2)
        self.assertIn('blocked lanes exceed total lanes',validate_first_report(self.record))

    def test_boolean_lane_count_is_rejected(self):
        self.record['blocked_lanes']=True
        self.assertTrue(any('invalid blocked_lanes' in issue for issue in validate_first_report(self.record)))


class ChoiceAuditTest(unittest.TestCase):
    def test_pending_set_excludes_future_and_served_records(self):
        frame = pd.DataFrame(dict(base_row=[1, 2, 3, 4], arrival=[0., 1., 2., 100.],
            completion=[15., 30., 45., 115.], service_minutes=[15]*4,
            grade=[4, 2, 4, 4], model_score=[.1, .2, .7, .99], historical_score=[.1]*4))
        result = choices(frame)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]['pending_ids'], [2, 3])
        self.assertEqual(result[0]['model_id'], 3)
        self.assertEqual(result[0]['historical_id'], 2)
        self.assertEqual(result[0]['random_hit'], .5)

    def test_simultaneous_arrivals_use_id_tie_break(self):
        frame = pd.DataFrame(dict(base_row=[2, 1], arrival=[.1, .1],
            completion=[30.1, 15.1], service_minutes=[15]*2,
            grade=[4, 2], model_score=[.5]*2, historical_score=[.5]*2))
        result = choices(frame)
        self.assertEqual(result[0]['model_id'], 1)
        self.assertEqual(result[0]['pending_ids'], [1, 2])
        self.assertEqual(result[0]['random_hit'], .5)


class QueueTests(unittest.TestCase):
    def test_future_high_priority_cannot_jump_first_arrival(self):
        completed, _, _ = simulate(np.array([0., 1., 2.]), np.array([0., .2, .9]),
                                   np.arange(3), 5, 30)
        np.testing.assert_array_equal(completed, [5, 15, 10])

    def test_idle_clock_and_horizon(self):
        completed, _, _ = simulate(np.array([10., 10., 20.]), np.zeros(3),
                                   np.array([3, 1, 2]), 5, 24)
        np.testing.assert_allclose(completed, [20, 15, np.nan])

    def test_priority_changes_order_but_not_capacity(self):
        arrival = np.arange(8, dtype=float)
        fifo, _, _ = simulate(arrival, np.zeros(8), np.arange(8), 5, 21)
        ranked, _, _ = simulate(arrival, np.arange(8), np.arange(8), 5, 21)
        self.assertEqual(np.isfinite(fifo).sum(), 4)
        self.assertEqual(np.isfinite(ranked).sum(), 4)
        self.assertEqual(ranked[0], fifo[0])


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
