import unittest

import numpy as np

from solarlab.solar_cell import analyze_solar_cell, calculate_photocurrent


class PhotocurrentTests(unittest.TestCase):
    def test_spectral_contributions_and_area(self):
        flux = [5e10, 3e10, 2e10]
        eqe = [0.8, 0.75, 0.0]
        # The first two bins give 6.4 and 3.6 nA per cm².
        for area in (1.0, 2.5):
            current = calculate_photocurrent(flux, eqe, area)
            np.testing.assert_allclose(current, 10e-9 * area, rtol=1e-12)
        reduced = calculate_photocurrent(flux, [0.8, 0.5, 0.0], 1.0)
        np.testing.assert_allclose(reduced, 8.8e-9, rtol=1e-12)

    def test_zero_flux_or_zero_collection(self):
        self.assertEqual(calculate_photocurrent([0], [1], 1), 0)
        self.assertEqual(calculate_photocurrent([5e10], [0], 1), 0)

    def test_invalid_spectrum_or_area(self):
        for args in (
            ([], [], 1), ([1, 2], [1], 1), ([[1]], [[1]], 1),
            ([-1], [1], 1), ([np.inf], [1], 1), ([1], [np.nan], 1),
            ([1], [-0.1], 1), ([1], [80], 1), ([1], [1], 0), ([1], [1], np.inf),
        ):
            with self.subTest(args=args), self.assertRaises(ValueError):
                calculate_photocurrent(*args)


class SolarCellTests(unittest.TestCase):
    def test_sample_sweep(self):
        voltage = [0, 0.018, 0.036, 0.054]
        data = analyze_solar_cell(voltage, I0=1e-9, VT=0.026, Iph=1e-8)
        self.assertEqual(list(data), [
            "Voltage (V)", "Photocurrent (A)", "Diode current (A)",
            "Output current (A)", "Power (W)",
        ])
        np.testing.assert_array_equal(data["Voltage (V)"], voltage)
        np.testing.assert_allclose(data["Photocurrent (A)"] * 1e9, 10)
        np.testing.assert_allclose(data["Diode current (A)"] * 1e9,
                                   [0, 0.99832173, 2.99328973, 6.97987763])
        np.testing.assert_allclose(data["Output current (A)"] * 1e9,
                                   [10, 9.00167827, 7.00671027, 3.02012237])
        np.testing.assert_allclose(data["Power (W)"] * 1e12,
                                   [0, 162.03021, 252.24157, 163.08661])

    def test_open_circuit_and_above(self):
        voc = 0.026 * np.log(11)
        data = analyze_solar_cell([voc, voc + 0.001], 1e-9, 0.026, 1e-8)
        self.assertAlmostEqual(data.loc[0, "Output current (A)"], 0, delta=1e-22)
        self.assertAlmostEqual(data.loc[0, "Power (W)"], 0, delta=1e-23)
        self.assertLess(data.loc[1, "Output current (A)"], 0)
        self.assertLess(data.loc[1, "Power (W)"], 0)

    def test_dark_scalar_voltage(self):
        data = analyze_solar_cell(0.026 * np.log(2), 1e-9, 0.026, 0)
        self.assertEqual(data.shape, (1, 5))
        np.testing.assert_allclose(data["Output current (A)"], -1e-9)

    def test_invalid_photocurrent(self):
        for value in (-1, np.inf, np.nan, [1, 2]):
            with self.subTest(Iph=value), self.assertRaises(ValueError):
                analyze_solar_cell(0, 1e-9, 0.026, value)
