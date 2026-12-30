import unittest

import numpy as np

from solarlab.measurements import load_outdoor_scans, select_curve


class OutdoorMeasurementsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scans = load_outdoor_scans()

    def test_voltage_and_current_stay_paired(self):
        self.assertEqual(len(self.scans), 35)
        for row in self.scans.itertuples():
            with self.subTest(cell=row.cell_id, date=row.meas_time, scan=row.scan):
                data = select_curve(self.scans, row.cell_id, row.meas_time, row.scan)
                self.assertEqual(len(data), 141)
                np.testing.assert_array_equal(data["voltage_V"], row.v)
                np.testing.assert_array_equal(data["j_raw_mA_cm2"], row.j)
                np.testing.assert_array_equal(data["j_out_mA_cm2"], -np.asarray(row.j))

    def test_output_power_changes_sign(self):
        data = select_curve(self.scans, "D1_P2", "2022-01-17", "FOR")
        power = data.set_index("voltage_V")["p_out_mW_cm2"]
        self.assertEqual(power.loc[0.0], 0)
        self.assertAlmostEqual(power.loc[0.8], 15.661504)
        self.assertAlmostEqual(power.loc[1.2], -14.0745)

    def test_missing_scan_is_not_filled(self):
        with self.assertRaisesRegex(ValueError, "got 0"):
            select_curve(self.scans, "D1_P4", "2022-01-17", "REV")

    def test_order_is_independent_of_scan_label(self):
        # The source stores this particular REV trace in ascending voltage order.
        curve = select_curve(self.scans, "D1_P4", "2022-10-12", "REV")
        self.assertTrue(curve["voltage_V"].is_monotonic_increasing)
        other = select_curve(self.scans, "D1_P2", "2022-10-12", "REV")
        self.assertTrue(other["voltage_V"].is_monotonic_decreasing)
