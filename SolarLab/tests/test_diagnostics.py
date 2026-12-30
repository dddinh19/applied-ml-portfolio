"""Regression checks for the C10 screening metrics and interpolation boundaries."""

import unittest

import numpy as np
import pandas as pd

from solarlab.diagnostics import aligned_output, compare_scans, scan_diagnostics
from solarlab.measurements import load_outdoor_scans, select_curve


def curve(voltage, current):
    return pd.DataFrame({"voltage_V": voltage, "j_out_mA_cm2": current})


def peak(power):
    return {"Pmax_mW_cm2": power}


class HysteresisTests(unittest.TestCase):
    def test_reference_measurements_and_sign(self):
        raw = load_outdoor_scans()
        fwd = select_curve(raw, "D1_P2", "2022-01-17", "FOR")
        rev = select_curve(raw, "D1_P2", "2022-01-17", "REV")
        pf = peak(fwd["p_out_mW_cm2"].max())
        pr = peak(rev["p_out_mW_cm2"].max())
        result = compare_scans(fwd, rev, pf, pr)
        self.assertEqual(result["pair_status"], "paired")
        self.assertEqual(result["n_common_output"], 115)
        self.assertAlmostEqual(result["v_at_max_abs_dj_V"], 1.14)
        self.assertAlmostEqual(result["dj_at_max_abs_mA_cm2"], -0.460437)
        self.assertAlmostEqual(result["delta_pmax_mW_cm2"], 0.1315625)
        self.assertAlmostEqual(result["HI_vs_FOR_percent"], 0.746715, places=6)
        pair = aligned_output(fwd, rev).set_index("voltage_V")
        self.assertAlmostEqual(pair.loc[0.96, "delta_p"], 0.132)
        self.assertEqual(result, compare_scans(fwd, rev.iloc[::-1], pf, pr))

    def test_unequal_grids_interpolate_only_in_shared_output_range(self):
        fwd = curve([0, 0.4, 0.8, 1.2], [10, 8, 6, 4])
        rev = curve([1.0, 0.6, 0.2], [-1, 6, 8])
        pair = aligned_output(fwd, rev)
        np.testing.assert_allclose(pair["voltage_V"], [0.2, 0.4, 0.6, 0.8])
        np.testing.assert_allclose(pair["delta_j"], [-1, -1, -1, -3.5])
        result = compare_scans(fwd, rev, peak(4.8), peak(3.6))
        self.assertEqual(result["pair_status"], "interpolated")
        self.assertAlmostEqual(result["HI_vs_FOR_percent"], -25)

    def test_unusable_pairs_do_not_imply_zero_hysteresis(self):
        fwd = curve([0.0, 0.1], [10, 9])
        cases = [
            (None, peak(1), "missing_REV"),
            (curve([0.2, 0.3], [8, 7]), peak(1), "insufficient_overlap"),
            (curve([0.1, 0.1], [7, 8]), peak(1), "invalid_samples"),
            (fwd, peak(0), "check_power"),
        ]
        for rev, pr, status in cases:
            with self.subTest(status=status):
                result = compare_scans(fwd, rev, peak(1), pr)
                self.assertEqual(result["pair_status"], status)
                self.assertTrue(np.isnan(result["HI_vs_FOR_percent"]))


class ShapeTests(unittest.TestCase):
    def test_measured_slope_and_window_dependent_recovery(self):
        raw = load_outdoor_scans()
        initial = select_curve(raw, "D1_P2", "2022-01-17", "FOR")
        first = scan_diagnostics(initial, {
            "Voc_V": 1.148584093, "Jsc_mA_cm2": 20.5775, "Vmp_V": 0.97,
            "Jmp_mA_cm2": 18.16375,
        })
        self.assertAlmostEqual(first["m_sc_50mV"], -0.65792727)
        self.assertAlmostEqual(first["r_app_sc_20mV"], 975.514584, places=5)
        self.assertAlmostEqual(first["Jmp_over_Jsc"] * first["Vmp_over_Voc"], 0.7454557)
        later = select_curve(raw, "D1_P2", "2022-04-13", "FOR")
        second = scan_diagnostics(later, {
            "Voc_V": 1.1549, "Jsc_mA_cm2": 20.67, "Vmp_V": 0.97, "Jmp_mA_cm2": 18.5,
        })
        self.assertAlmostEqual(second["max_delta_m_20mV"], 0.269, places=3)
        self.assertEqual(second["s_kink_windows"], 1)
        self.assertFalse(second["s_kink_candidate"])

    def test_simulated_recovery_and_control(self):
        v = np.arange(-20, 121) / 100
        smooth = 20 - 0.1 * v - 20 * np.exp((v - 1.1) / 0.06)
        for step, expected_hits in [(0, 0), (6, 4)]:
            j = smooth - step / (1 + np.exp(-(v - 0.85) / 0.018))
            k = np.argmax(v * j)
            row = scan_diagnostics(curve(v, j), {
                "Voc_V": np.interp(0, j[::-1], v[::-1]),
                "Jsc_mA_cm2": np.interp(0, v, j),
                "Vmp_V": v[k],
                "Jmp_mA_cm2": j[k],
            })
            self.assertEqual(row["s_kink_tested"], 4)
            self.assertEqual(row["s_kink_windows"], expected_hits)
            self.assertEqual(row["s_kink_candidate"], step > 0)

    def test_positive_slopes_and_insufficient_samples(self):
        v = np.arange(-10, 11) / 100
        metrics = {"Voc_V": 1, "Jsc_mA_cm2": 20, "Vmp_V": 0.8, "Jmp_mA_cm2": 15}
        result = scan_diagnostics(curve(v, 20 + v), metrics)
        self.assertEqual(result["n_nonnegative_slopes"], 5)
        self.assertTrue(np.isnan(result["r_app_sc_30mV"]))
        self.assertEqual(result["s_kink_tested"], 0)
        flat = scan_diagnostics(curve(v, np.full_like(v, 20.2)), metrics)
        self.assertEqual(flat["m_sc_50mV"], 0.0)
        self.assertTrue(np.isnan(flat["r_app_sc_40mV"]))
        sparse = scan_diagnostics(curve([0, 0.5, 1], [20, 15, 0]), metrics)
        self.assertTrue(np.isnan(sparse["m_sc_20mV"]))
        self.assertEqual(sparse["n_nonnegative_slopes"], 0)
