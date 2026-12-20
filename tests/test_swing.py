import unittest
import numpy as np
from app import DerivativeSeries, swing_rate


class SwingTests(unittest.TestCase):
    def test_straight_projected_velocity_and_signed_turn(self):
        times = np.array([0.0, .25, .5])
        mask = np.ones(3, dtype=bool)
        for vx, expected in [(10., 90.), (-10., -90.), (0., 0.)]:
            vel = np.array([[0., 5., -10.], [0., 3., -10.], [vx, -90., -10.]])
            series = DerivativeSeries(vel, mask, [], 1)
            result, valid = swing_rate(times, series, mask)
            self.assertEqual(valid.tolist(), [False, True, False])
            self.assertAlmostEqual(result[1], expected)
        series.values[:] = [[4., 0., 10.], [3., -1., 7.5], [2., -2., 5.]]
        self.assertAlmostEqual(swing_rate(times, series, mask)[0][1], 0.)
        series.values[2] = [0, 50, 0]
        self.assertFalse(swing_rate(times, series, mask)[1].any())
