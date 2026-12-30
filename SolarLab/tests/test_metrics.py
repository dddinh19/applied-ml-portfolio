import unittest

import numpy as np

from solarlab.measurements import load_outdoor_scans, select_curve
from solarlab.metrics import extract_intercepts, value_at_zero


class InterceptTests(unittest.TestCase):
    def test_exact_zero_at_endpoint_or_inside(self):
        self.assertEqual(value_at_zero([0, 1], [20, 14]), 20)
        self.assertEqual(value_at_zero([1, 0, -1], [5, 6, 7]), 6)

    def test_same_interpolation_in_both_directions(self):
        self.assertAlmostEqual(value_at_zero([3, -1], [1, 1.2]), 1.15)
        self.assertAlmostEqual(value_at_zero([-1, 3], [1.2, 1]), 1.15)

    def test_neither_extrapolate_nor_pick_an_arbitrary_crossing(self):
        for x in ([3, 1], [1, -1, 1], [0, 0], [0, 1, -1]):
            with self.subTest(x=x), self.assertRaises(ValueError):
                value_at_zero(x, np.arange(len(x)))

    def test_reject_invalid_inputs(self):
        for x, y in [([], []), ([1], [2, 3]), ([[0]], [[1]]),
                     ([0, np.nan], [2, 3]), ([-1, 1], [2, np.inf])]:
            with self.subTest(x=x, y=y), self.assertRaises(ValueError):
                value_at_zero(x, y)

    def test_measured_pair(self):
        scans = load_outdoor_scans()
        for direction, jsc, voc in [("FOR", 20.57750, 1.148584093),
                                    ("REV", 20.61563, 1.146125454)]:
            curve = select_curve(scans, "D1_P2", "2022-01-17", direction)
            result = extract_intercepts(curve)
            self.assertAlmostEqual(result["Jsc_mA_cm2"], jsc)
            self.assertAlmostEqual(result["Voc_V"], voc, places=8)
