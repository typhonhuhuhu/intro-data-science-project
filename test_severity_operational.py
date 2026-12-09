"""Catch future-snapshot leakage and invalid lane states at first-report intake."""
import unittest

from severity_operational import validate_first_report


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


if __name__=='__main__':
    unittest.main()
