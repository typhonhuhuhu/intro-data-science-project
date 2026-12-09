import unittest

import pandas as pd

from severity_queue_choice_audit import choices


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


if __name__ == '__main__':
    unittest.main()
