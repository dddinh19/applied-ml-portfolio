import unittest

import numpy as np

from solarlab.diode import analyze_diode


class DiodeTests(unittest.TestCase):
    def test_equilibrium(self):
        result = analyze_diode(0, I0=1e-9, VT=0.026)
        self.assertEqual(result.shape, (1, 4))
        self.assertEqual(result.loc[0, "Diffusion current (A)"], 1e-9)
        self.assertEqual(result.loc[0, "Drift current (A)"], -1e-9)
        self.assertEqual(result.loc[0, "Diode current (A)"], 0.0)

    def test_both_bias_directions(self):
        # Choose voltages that halve and double the forward component.
        voltage = 0.025 * np.log([0.5, 1.0, 2.0])
        result = analyze_diode(voltage, I0=2e-9, VT=0.025)
        np.testing.assert_array_equal(result["Voltage (V)"], voltage)
        np.testing.assert_allclose(result["Diffusion current (A)"], [1e-9, 2e-9, 4e-9])
        np.testing.assert_array_equal(result["Drift current (A)"], [-2e-9] * 3)
        np.testing.assert_allclose(result["Diode current (A)"], [-1e-9, 0, 2e-9])

    def test_example_current_balance(self):
        result = analyze_diode([-0.018, 0, 0.018, 0.036, 0.054], 1e-9, 0.026)
        components = result["Diffusion current (A)"] + result["Drift current (A)"]
        np.testing.assert_allclose(result["Diode current (A)"], components, rtol=1e-12)
        self.assertTrue(result["Diode current (A)"].is_monotonic_increasing)

    def test_precision_near_zero(self):
        # For tiny x, exp(x) - 1 is approximately x, even if exp(x) rounds to 1.
        x = np.array([-1e-17, 0.0, 1e-17])
        result = analyze_diode(0.026 * x, 1e-9, 0.026)
        np.testing.assert_allclose(result["Diode current (A)"] / 1e-9, x, rtol=1e-12, atol=0)

    def test_invalid_inputs(self):
        for value in (0, -1, np.inf, np.nan, [1]):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    analyze_diode([0], value, 0.026)
                with self.assertRaises(ValueError):
                    analyze_diode([0], 1e-9, value)
        for voltage in ([[0, 1]], [0, np.nan], np.inf):
            with self.assertRaises(ValueError):
                analyze_diode(voltage, 1e-9, 0.026)


if __name__ == "__main__":
    unittest.main()
