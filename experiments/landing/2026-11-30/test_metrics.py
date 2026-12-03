"""Regression checks for the published landing verification rules."""
import json
import unittest

import numpy as np

from evaluate import low_speed_success
from paper_landing import PROTOCOL
from report import window_mean


class LandingMetricsTest(unittest.TestCase):
    def test_low_speed_at_and_beyond_boundaries(self):
        rule = json.loads(PROTOCOL.read_text())["low_speed"]
        p = np.array([2.0, 0.0, 0.15], dtype=np.float32)
        speed = np.float32(0.3)
        self.assertTrue(low_speed_success(p, speed, rule))
        self.assertFalse(low_speed_success(p, np.nextafter(speed, np.float32(np.inf)), rule))
        for index, edge in ((0, 1.75), (0, 2.25), (1, -.25), (1, .25)):
            with self.subTest(index=index, edge=edge):
                at_edge = p.copy()
                at_edge[index] = edge
                self.assertFalse(low_speed_success(at_edge, speed, rule))
                at_edge[index] = np.nextafter(at_edge[index], p[index])
                self.assertTrue(low_speed_success(at_edge, speed, rule))
        p[2] = np.nextafter(p[2], np.float32(np.inf))
        self.assertFalse(low_speed_success(p, speed, rule))

    def test_curve_average_uses_interval_length_and_interpolation(self):
        x = np.array([0, 1, 3, 4])
        y = np.array([0, 0, 1, 1])
        self.assertAlmostEqual(window_mean(x, y, .5, 2.5), .28125)
        self.assertAlmostEqual(window_mean(x, y, 3, 5), 1)


if __name__ == "__main__":
    unittest.main()
