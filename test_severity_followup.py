"""Regression for deadline stability after CSV round trips."""
import io
import unittest

import numpy as np
import pandas as pd

from severity_followup import queue_metric


class DeadlineTests(unittest.TestCase):
    def test_exact_deadline_and_csv_round_trip(self):
        arrival = np.array([10.123456789, 90.333333333, 130.1])
        frame = pd.DataFrame(dict(grade=[4,4,4], arrival=arrival, stop=480.,
            completion=arrival+np.array([30.,30.000001,29.999999])))
        original = queue_metric(frame)
        restored = queue_metric(pd.read_csv(io.StringIO(frame.to_csv(index=False))))
        self.assertEqual(original['grade4_within30'], 2)
        self.assertEqual(restored, original)


if __name__=='__main__':
    unittest.main()
