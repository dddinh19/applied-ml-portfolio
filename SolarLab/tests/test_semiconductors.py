import unittest

import numpy as np

from solarlab.semiconductors import analyze_photons


class PhotonTests(unittest.TestCase):
    def test_energy_and_losses(self):
        result = analyze_photons([310, 620, 1240], 2.0)
        np.testing.assert_allclose(result["Energy (eV)"], [4, 2, 1])
        np.testing.assert_allclose(result["Thermalization (eV)"], [2, 0, 0])
        np.testing.assert_allclose(result["Transmission (eV)"], [0, 0, 1])

    def test_cutoff_and_boolean_filter(self):
        # Rounding energy to three decimals before comparing would hide this boundary.
        result = analyze_photons([774.99, 775, 775.01], 1.6)
        self.assertEqual(result["Can excite"].dtype, bool)
        selected = result.loc[result["Can excite"], "Wavelength (nm)"]
        self.assertEqual(selected.tolist(), [774.99, 775])
        self.assertEqual(result.loc[1, "Thermalization (eV)"], 0)
        self.assertEqual(result.loc[1, "Transmission (eV)"], 0)

    def test_energy_balance_per_photon(self):
        wavelengths = np.array([400, 500, 600, 700, 775, 850, 1000])
        result = analyze_photons(wavelengths, 1.6)
        np.testing.assert_array_equal(result["Wavelength (nm)"], wavelengths)
        self.assertEqual(result["Can excite"].sum(), 5)
        accounted = (
            1.6 * result["Can excite"]
            + result["Thermalization (eV)"]
            + result["Transmission (eV)"]
        )
        np.testing.assert_allclose(accounted, 1240.0 / wavelengths)

    def test_invalid_inputs(self):
        for value in (0, -1, np.nan, np.inf):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    analyze_photons([700, value], 1.6)
                with self.assertRaises(ValueError):
                    analyze_photons([700], value)
        with self.assertRaises(ValueError):
            analyze_photons([[700, 800]], 1.6)
        with self.assertRaises(ValueError):
            analyze_photons([700, 800], [1.6, 2.0])


if __name__ == "__main__":
    unittest.main()
