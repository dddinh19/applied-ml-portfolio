import unittest

import numpy as np

from solarlab.circuits import operating_point, parallel_resistance, series_resistance
from solarlab.electricity import df


class ResistanceTests(unittest.TestCase):
    def test_three_equal_resistors(self):
        self.assertEqual(series_resistance([20, 20, 20]), 60)
        self.assertAlmostEqual(parallel_resistance([20, 20, 20]), 20 / 3)

    def test_unequal_resistors(self):
        resistors = np.array([10, 30])
        self.assertEqual(series_resistance(resistors), 40)
        self.assertAlmostEqual(parallel_resistance(resistors), 7.5)

    def test_single_resistor(self):
        self.assertEqual(series_resistance([4.5]), 4.5)
        self.assertAlmostEqual(parallel_resistance([4.5]), 4.5)

    def test_invalid_loads(self):
        for calculate in (series_resistance, parallel_resistance):
            for values in ([], [[20, 20]], [20, 0], [-5], [np.inf], [np.nan]):
                with self.subTest(function=calculate.__name__, values=values):
                    with self.assertRaises(ValueError):
                        calculate(values)

    def test_cell_b_operating_points(self):
        v = df["voltage_V"].to_numpy()
        i_ma = df["cell_B_mA"].to_numpy()
        resistors = [20, 20]
        # Intersections with the sample curve, using I in mA.
        # I = 31 - 25V at 40 Ω and I = 20 - 5V at 20 Ω and 10 Ω.
        cases = [
            (series_resistance(resistors), (0.62, 15.5, 9.61)),
            (20, (4 / 11, 200 / 11, 800 / 121)),
            (parallel_resistance(resistors), (4 / 21, 400 / 21, 1600 / 441)),
        ]
        for resistance, expected in cases:
            with self.subTest(ohms=resistance):
                np.testing.assert_allclose(operating_point(v, i_ma, resistance), expected)


if __name__ == "__main__":
    unittest.main()
