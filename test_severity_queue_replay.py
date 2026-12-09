"""Specific regressions for arrival-aware priority and fixed reviewer capacity."""
import unittest
import numpy as np
from severity_queue_replay import simulate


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


if __name__ == "__main__":
    unittest.main()
